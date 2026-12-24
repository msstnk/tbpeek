from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """RMSNorm implemented using only basic operations for ONNX compatibility."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w_gate(x)) * self.w_up(x)
        x = self.dropout(x)
        return self.w_down(x)


class CausalSelfAttention(nn.Module):
    """Causal Multi-Head Attention constructed with standard ops (without SDPA)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~attn_mask, -1e4)

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(bsz, seq_len, d_model)
        return self.resid_dropout(self.out_proj(out))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class PredictionHead(nn.Module):
    """(mu, sigma) prediction head using RMSNorm -> SwiGLU -> Linear(bias=True)."""

    def __init__(self, d_model: int, num_chunks: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.swiglu = SwiGLU(d_model, d_model * 2, dropout=0.0)
        self.proj = nn.Linear(d_model, 2 * num_chunks, bias=True)

        # Initialize bias so initial sigma is ~1.0 to prevent NLL gradient explosion early in training
        with torch.no_grad():
            self.proj.bias[:num_chunks].zero_()
            self.proj.bias[num_chunks:].fill_(0.5413)  # softplus(0.5413) ~= 1.0

    def forward(self, h_last: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.swiglu(self.norm(h_last))
        out = self.proj(x)
        mu, raw_sigma = out.chunk(2, dim=-1)
        sigma = F.softplus(raw_sigma) + 1e-6
        return mu, sigma


class TrendPredictor(nn.Module):
    def __init__(
        self,
        patch_size: int = 64,
        in_channels: int = 3,  # [norm_value, diff, is_valid]
        max_patches: int = 160,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 5,
        ffn_mult: int = 2,
        conv_kernel_size: int = 5,
        num_chunks: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.max_patches = max_patches
        self.d_model = d_model
        self.conv_kernel_size = conv_kernel_size
        self.num_chunks = num_chunks

        self.front_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=conv_kernel_size,
            groups=in_channels,
            bias=True,
        )

        self.patch_embed = nn.Linear(patch_size * in_channels, d_model, bias=False)
        self.pos_embed = nn.Parameter(torch.randn(1, max_patches, d_model) * 0.02)
        self.embed_dropout = nn.Dropout(dropout)

        ffn_hidden_dim = d_model * ffn_mult
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_hidden_dim=ffn_hidden_dim,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )

        # Conditioning embedding for [log(in_steps), log(horizon_steps)]
        self.cond_proj = nn.Linear(2, d_model, bias=True)
        self.head = PredictionHead(d_model=d_model, num_chunks=num_chunks)

        causal = torch.tril(torch.ones(max_patches, max_patches, dtype=torch.bool))
        eye = torch.eye(max_patches, dtype=torch.bool)
        self.register_buffer(
            "causal_mask", causal.view(1, 1, max_patches, max_patches), persistent=False
        )
        self.register_buffer(
            "eye_mask", eye.view(1, 1, max_patches, max_patches), persistent=False
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        last_idx: torch.Tensor,
        in_steps: torch.Tensor,
        horizon_steps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, S, patch_size, 3] (float32: [norm, diff, is_valid])
            mask: [B, S] (bool, True=valid patch)
            last_idx: [B] (int64, index of last valid patch)
            in_steps: [B] (float32, exact number of valid input steps)
            horizon_steps: [B] (float32, target prediction horizon in steps)
        """
        bsz, seq_len, patch_size, channels = x.shape

        x_seq = x.reshape(bsz, seq_len * patch_size, channels).transpose(1, 2)
        x_seq = F.pad(x_seq, (self.conv_kernel_size - 1, 0))
        x_seq = self.front_conv(x_seq)
        x_patched = x_seq.transpose(1, 2).reshape(bsz, seq_len, patch_size * channels)

        h = self.patch_embed(x_patched) + self.pos_embed[:, :seq_len, :]
        h = self.embed_dropout(h)

        causal = self.causal_mask[:, :, :seq_len, :seq_len]
        eye = self.eye_mask[:, :, :seq_len, :seq_len]
        key_mask = mask.unsqueeze(1).unsqueeze(2)
        attn_mask = (causal & key_mask) | eye

        for block in self.blocks:
            h = block(h, attn_mask)

        gather_idx = last_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_model)
        h_last = torch.gather(h, dim=1, index=gather_idx).squeeze(1)

        log_in = torch.log(torch.clamp(in_steps.to(x.dtype), min=1.0))
        log_horizon = torch.log(torch.clamp(horizon_steps.to(x.dtype), min=1.0))
        cond = torch.stack([log_in, log_horizon], dim=-1)  # [B, 2]
        h_last = h_last + self.cond_proj(cond)

        return self.head(h_last)


def export_onnx(
    model: TrendPredictor,
    output_path: str | Path,
    fixed_seq_len: bool = True,
) -> None:
    model.eval()
    device = next(model.parameters()).device

    seq_len = model.max_patches
    dummy_x = torch.randn(
        1, seq_len, model.patch_size, model.in_channels, device=device
    )
    dummy_mask = torch.ones(1, seq_len, dtype=torch.bool, device=device)
    dummy_last_idx = torch.tensor([seq_len - 1], dtype=torch.int64, device=device)
    dummy_in_steps = torch.tensor(
        [float(seq_len * model.patch_size)], dtype=torch.float32, device=device
    )
    dummy_horizon_steps = torch.tensor(
        [float(seq_len * model.patch_size) * 0.2], dtype=torch.float32, device=device
    )

    dynamic_axes = {
        "x": {0: "batch_size"},
        "mask": {0: "batch_size"},
        "last_idx": {0: "batch_size"},
        "in_steps": {0: "batch_size"},
        "horizon_steps": {0: "batch_size"},
        "mu": {0: "batch_size"},
        "sigma": {0: "batch_size"},
    }
    if not fixed_seq_len:
        dynamic_axes["x"][1] = "seq_len"
        dynamic_axes["mask"][1] = "seq_len"

    torch.onnx.export(
        model,
        (dummy_x, dummy_mask, dummy_last_idx, dummy_in_steps, dummy_horizon_steps),
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["x", "mask", "last_idx", "in_steps", "horizon_steps"],
        output_names=["mu", "sigma"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )


def laplace_nll_loss(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Laplace negative log-likelihood loss (robust to outliers and spikes)."""
    safe_sigma = torch.clamp(sigma, min=0.05)
    nll = torch.log(2.0 * safe_sigma) + torch.abs(target - mu) / safe_sigma
    return nll.mean()
