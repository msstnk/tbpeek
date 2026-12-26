"""Quantile trend-prediction encoder (patch transformer) and its ONNX export."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """RMSNorm implemented using only basic operations for ONNX compatibility."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale x by the inverse RMS over the last dim."""
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """SiLU-gated linear unit followed by the down projection."""
        x = F.silu(self.w_gate(x)) * self.w_up(x)
        x = self.dropout(x)
        return self.w_down(x)


class CausalSelfAttention(nn.Module):
    """Causal multi-head attention: SDPA normally, a manual matmul path for ONNX export."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Multi-head attention restricted by attn_mask."""
        bsz, seq_len, d_model = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if torch.onnx.is_in_onnx_export():
            # Manual path: this is the exported graph.
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(~attn_mask, -1e9)
            attn = torch.softmax(scores, dim=-1)
            attn = self.attn_dropout(attn)
            out = torch.matmul(attn, v)
        else:
            # attn_mask is the composite (causal & key_valid) | diagonal
            # bool mask, not purely causal, so is_causal cannot be used.
            # The diagonal keeps every row non-empty (no NaN).
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
            )
        out = out.transpose(1, 2).reshape(bsz, seq_len, d_model)
        return self.resid_dropout(self.out_proj(out))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: attention then SwiGLU FFN."""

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
        """Residual attention and FFN."""
        x = x + self.attn(self.norm1(x), attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


# Quantile levels of the output; the median (0.50) is the centre, and
# the 0.16 / 0.84 pair gives Sigma = (Q84 - Q16) / 2.
TAUS = (0.02, 0.05, 0.16, 0.30, 0.50, 0.70, 0.84, 0.95, 0.98)
NUM_Q = len(TAUS)
MEDIAN_IDX = TAUS.index(0.50)


class PredictionHead(nn.Module):
    """Quantile head: RMSNorm -> SwiGLU -> Linear(bias=True) -> q [B, chunks, K].

    q[:, c, k] is the TAUS[k] quantile of chunk c's future mean level
    (tailRef-relative). The median is a raw output (the level itself);
    the other K - 1 raw outputs are gaps, turned into a monotone q by
    accumulating softplus(gap) outward from the median.
    """

    def __init__(self, d_model: int, num_chunks: int) -> None:
        super().__init__()
        self.num_chunks = num_chunks
        self.norm = RMSNorm(d_model)
        self.swiglu = SwiGLU(d_model, d_model * 2, dropout=0.0)
        self.proj = nn.Linear(d_model, num_chunks * NUM_Q, bias=True)

        with torch.no_grad():
            b = self.proj.bias.view(num_chunks, NUM_Q)
            b.zero_()
            gap = [k for k in range(NUM_Q) if k != MEDIAN_IDX]
            b[:, gap] = -2.2  # softplus(-2.2) ~= 0.1

    def forward(self, h_last: torch.Tensor) -> torch.Tensor:
        """h_last [B, d_model] -> monotone quantiles [B, chunks, NUM_Q]."""
        x = self.swiglu(self.norm(h_last))
        raw = self.proj(x).view(-1, self.num_chunks, NUM_Q)
        m = MEDIAN_IDX
        med = raw[..., m : m + 1]
        # gaps ordered outward: lower side raw[m-1], raw[m-2], ...; upper side raw[m+1], ...
        up = torch.cumsum(F.softplus(raw[..., m + 1 :]), dim=-1)
        lo = torch.cumsum(F.softplus(raw[..., :m].flip(-1)), dim=-1).flip(-1)
        return torch.cat([med - lo, med, med + up], dim=-1)


class TrendPredictor(nn.Module):
    """Patch transformer trunk plus quantile head; forward() gives q [B, chunks, NUM_Q]."""

    def __init__(
        self,
        patch_size: int = 32,
        in_channels: int = 2,  # [value, value diff]
        max_patches: int = 256,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 5,
        ffn_mult: int = 2,
        num_chunks: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.max_patches = max_patches
        self.d_model = d_model
        self.num_chunks = num_chunks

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

        # Conditioning embedding for [log(in_steps), log(horizon_steps), log(scale_local / scale_global)]
        self.cond_proj = nn.Linear(3, d_model, bias=True)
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
        log_scale_ratio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, S, patch_size, 2] (float32: [value, value diff],
                the per-patch causal frame of the
                instance-normalized prefix)
            mask: [B, S] (bool, True=valid patch)
            last_idx: [B] (int64, index of last valid patch)
            in_steps: [B] (float32, exact number of valid input steps)
            horizon_steps: [B] (float32, target prediction horizon in steps)
            log_scale_ratio: [B] (float32, log of the origin frame's recent-window
                scale over its full-prefix scale)
        Returns:
            q [B, num_chunks, NUM_Q]: quantiles (TAUS) of each chunk's
            future mean level, tailRef-relative, non-decreasing in the
            last axis.
        """
        h = self.encode_all(x, mask)

        bsz = x.shape[0]
        gather_idx = last_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_model)
        h_last = torch.gather(h, dim=1, index=gather_idx).squeeze(1)

        log_in = torch.log(torch.clamp(in_steps.to(x.dtype), min=1.0))
        log_horizon = torch.log(torch.clamp(horizon_steps.to(x.dtype), min=1.0))
        cond = torch.stack([log_in, log_horizon, log_scale_ratio.to(x.dtype)], dim=-1)  # [B, 3]
        return self.head(h_last + self.cond_proj(cond))

    def encode_all(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        seg_id: torch.Tensor | None = None,
        pos_in_seg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Trunk forward: patch embedding + transformer blocks.

        Returns the hidden states at every patch position,
        [B, S, d_model], before the conditioning projection and
        the prediction head. forward() reads a single position
        (last_idx) out of this; dense (all-position) training reads
        every position. With seg_id / pos_in_seg None the
        computation is exactly the one forward() performed inline.

        Packed rows (seg_id [B, S] int, -1 = no segment; pos_in_seg
        [B, S] segment-local patch index): several series share a
        row, and each behaves as if it were alone -- attention is
        restricted to the same segment, the position embedding is
        indexed by the segment-local position.
        """
        bsz, seq_len, patch_size, channels = x.shape
        if seq_len > self.max_patches:
            raise ValueError(f"seq_len {seq_len} exceeds max_patches {self.max_patches}")

        pos = (
            self.pos_embed[:, :seq_len, :]
            if seg_id is None
            else self.pos_embed[0][pos_in_seg]
        )
        x_patched = x.reshape(bsz, seq_len, patch_size * channels)

        h = self.patch_embed(x_patched) + pos

        h = self.embed_dropout(h)

        causal = self.causal_mask[:, :, :seq_len, :seq_len]
        eye = self.eye_mask[:, :, :seq_len, :seq_len]
        key_mask = mask.unsqueeze(1).unsqueeze(2)
        if seg_id is not None:
            key_mask = key_mask & (seg_id.unsqueeze(2) == seg_id.unsqueeze(1)).unsqueeze(1)
        attn_mask = (causal & key_mask) | eye

        for block in self.blocks:
            h = block(h, attn_mask)

        return h


def export_onnx(
    model: TrendPredictor,
    output_path: str | Path,
    fixed_seq_len: bool = True,
) -> None:
    """Export the encoder to ONNX (inputs x, mask, last_idx, in_steps, horizon_steps, log_scale_ratio; output q)."""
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

    dummy_log_ratio = torch.zeros(1, dtype=torch.float32, device=device)

    dynamic_axes = {
        "x": {0: "batch_size"},
        "mask": {0: "batch_size"},
        "last_idx": {0: "batch_size"},
        "in_steps": {0: "batch_size"},
        "horizon_steps": {0: "batch_size"},
        "log_scale_ratio": {0: "batch_size"},
        "q": {0: "batch_size"},
    }
    if not fixed_seq_len:
        dynamic_axes["x"][1] = "seq_len"
        dynamic_axes["mask"][1] = "seq_len"

    torch.onnx.export(
        model,
        (
            dummy_x,
            dummy_mask,
            dummy_last_idx,
            dummy_in_steps,
            dummy_horizon_steps,
            dummy_log_ratio,
        ),
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["x", "mask", "last_idx", "in_steps", "horizon_steps", "log_scale_ratio"],
        output_names=["q"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
