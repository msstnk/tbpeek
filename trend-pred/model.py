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
    """(mu, sigma, env_lo, env_hi) prediction head using RMSNorm -> SwiGLU -> Linear(bias=True).

    mu is the per-chunk mean delta. sigma has 16 entries: the Laplace
    scale of each 16-way sub-chunk level around its parent chunk's
    level. env_lo / env_hi are the per-chunk envelope of the future
    raw points, as levels relative to tailRef (same frame as
    cumsum(mu)). env_lo is a raw linear output; env_hi = env_lo +
    softplus(raw width), so env_hi >= env_lo by construction.
    """

    N_SIGMA = 16  # width of the 16-level targets; TrendPredictor requires num_chunks == 4

    def __init__(self, d_model: int, num_chunks: int) -> None:
        super().__init__()
        self.num_chunks = num_chunks
        self.norm = RMSNorm(d_model)
        self.swiglu = SwiGLU(d_model, d_model * 2, dropout=0.0)
        self.proj = nn.Linear(d_model, num_chunks + self.N_SIGMA + 2 * num_chunks, bias=True)

        with torch.no_grad():
            b = self.proj.bias
            b.zero_()
            # softplus(0.5413) ~= 1.0 keeps early NLL gradients small
            b[num_chunks : num_chunks + self.N_SIGMA].fill_(0.5413)
            b[num_chunks + self.N_SIGMA : 2 * num_chunks + self.N_SIGMA].fill_(-1.0)
            # softplus(1.8546) ~= 2.0: initial envelope width (was +-1)
            b[2 * num_chunks + self.N_SIGMA :].fill_(1.8546)

    def forward(
        self, h_last: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.swiglu(self.norm(h_last))
        nc = self.num_chunks
        mu, raw_sigma, env_lo, raw_w = self.proj(x).split([nc, self.N_SIGMA, nc, nc], dim=-1)
        return mu, F.softplus(raw_sigma) + 0.05, env_lo, env_lo + F.softplus(raw_w)


class TrendPredictor(nn.Module):
    def __init__(
        self,
        patch_size: int = 32,
        in_channels: int = 2,  # [value, value diff]
        max_patches: int = 256,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 5,
        ffn_mult: int = 2,
        conv_kernel_size: int = 5,
        num_chunks: int = 4,
        dropout: float = 0.1,
        front_conv: bool = True,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.max_patches = max_patches
        self.d_model = d_model
        self.conv_kernel_size = conv_kernel_size
        self.num_chunks = num_chunks

        # front_conv=False: no conv module at all (identity front end)
        self.front_conv = (
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=conv_kernel_size,
                groups=in_channels,
                bias=True,
            )
            if front_conv
            else None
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
    ) -> tuple[torch.Tensor, ...]:
        """
        Args:
            x: [B, S, patch_size, 2] (float32: [value, value diff],
                the per-patch causal frame of the
                instance-normalized prefix)
            mask: [B, S] (bool, True=valid patch)
            last_idx: [B] (int64, index of last valid patch)
            in_steps: [B] (float32, exact number of valid input steps)
            horizon_steps: [B] (float32, target prediction horizon in steps)
        Returns:
            (mu, sigma, env_lo, env_hi, latent): mu [B, num_chunks]
            per-chunk mean deltas, sigma [B, 16] Laplace scales of the
            16 sub-chunk levels around their parent chunk level, env_lo /
            env_hi [B, num_chunks] min / max of the future points per
            chunk (tailRef-relative levels); latent [B, d_model] is the conditioned last-patch
            representation, exported so a separate refiner model can
            progressively double the prediction resolution.
        """
        h = self.encode_all(x, mask)

        bsz = x.shape[0]
        gather_idx = last_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_model)
        h_last = torch.gather(h, dim=1, index=gather_idx).squeeze(1)

        log_in = torch.log(torch.clamp(in_steps.to(x.dtype), min=1.0))
        log_horizon = torch.log(torch.clamp(horizon_steps.to(x.dtype), min=1.0))
        cond = torch.stack([log_in, log_horizon], dim=-1)  # [B, 2]
        h_last = h_last + self.cond_proj(cond)

        mu, sigma, env_lo, env_hi = self.head(h_last)
        return mu, sigma, env_lo, env_hi, h_last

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
        indexed by the segment-local position, and the causal front
        conv does not read taps from another segment (patch
        boundaries are segment boundaries, so the tap mask is
        constant over a patch except right after a boundary).
        """
        bsz, seq_len, patch_size, channels = x.shape
        if seq_len > self.max_patches:
            raise ValueError(f"seq_len {seq_len} exceeds max_patches {self.max_patches}")

        x_seq = x.reshape(bsz, seq_len * patch_size, channels).transpose(1, 2)
        k = self.conv_kernel_size
        if self.front_conv is None:  # no conv: nothing to pad or tap-mask
            pos = (
                self.pos_embed[:, :seq_len, :]
                if seg_id is None
                else self.pos_embed[0][pos_in_seg]
            )
        elif seg_id is None:
            x_seq = self.front_conv(F.pad(x_seq, (k - 1, 0)))
            pos = self.pos_embed[:, :seq_len, :]
        else:
            x_seq = F.pad(x_seq, (k - 1, 0))
            sp = seg_id.repeat_interleave(patch_size, dim=1)  # [B, T]
            spw = F.pad(sp, (k - 1, 0), value=-2).unfold(1, k, 1)  # [B, T, k]
            same = (spw == sp.unsqueeze(-1)) & (sp >= 0).unsqueeze(-1)
            win = x_seq.unfold(2, k, 1)  # [B, C, T, k]
            w = self.front_conv.weight.squeeze(1)  # [C, k]
            x_seq = (win * same.unsqueeze(1) * w[None, :, None, :]).sum(-1)
            x_seq = x_seq + self.front_conv.bias[None, :, None]
            pos = self.pos_embed[0][pos_in_seg]
        x_patched = x_seq.transpose(1, 2).reshape(bsz, seq_len, patch_size * channels)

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


class RefinerModel(nn.Module):
    """Resolution-multiplying refiner, exported as its own ONNX model.

    Takes the encoder latent and the current prediction as chunk mean
    *levels* [B, N] (relative to the input tail mean) and returns
    [B, factor * N] levels. The same model is called repeatedly; it
    is length-agnostic because every operation is per-chunk or a
    one-step shift. Children are composed of signed splits around the
    parent value so their average always equals the parent value:
    refinement adds shape only and cannot move the coarser
    prediction. It predicts values only, no distribution: the band
    stays the encoder's 4-chunk sigma.

    The standard configuration is factor 4 (4 -> 16 -> 64, two
    calls): each parent produces three splits (d_mid, d_left,
    d_right) -- the composition of two doubling steps predicted in
    one call -- and the children are (parent - d_mid - d_left,
    parent - d_mid + d_left, parent + d_mid - d_right, parent +
    d_mid + d_right). Factor 2 (4 -> 8 -> 16 -> 32 -> 64) is
    retained as an alternative: each parent produces one split d
    and the children are (parent - d, parent + d).
    """

    def __init__(
        self, latent_dim: int = 128, hidden_dim: int = 128, factor: int = 4
    ) -> None:
        super().__init__()
        if factor not in (2, 4):
            raise ValueError(f"factor must be 2 or 4, got {factor}")
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.factor = factor
        # Per-chunk input: latent ++ [value, prev_value, next_value, center]
        in_dim = latent_dim + 4
        self.in_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.norm = RMSNorm(hidden_dim)
        self.swiglu = SwiGLU(hidden_dim, hidden_dim * 2, dropout=0.0)
        self.out_proj = nn.Linear(hidden_dim, 1 if factor == 2 else 3, bias=True)
        # Zero-init so an untrained refiner splits flat (children == parent).
        with torch.no_grad():
            self.out_proj.weight.zero_()
            self.out_proj.bias.zero_()

    def forward(
        self,
        latent: torch.Tensor,
        values: torch.Tensor,
        pos: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            latent: [B, latent_dim] encoder latent
            values: [B, N] chunk mean levels at the current resolution
            pos: [B, N] center fraction of each chunk within the horizon
        Returns:
            [B, factor * N] chunk mean levels at the finer resolution
        """
        bsz, n = values.shape
        v_prev = torch.cat([values[:, :1], values[:, :-1]], dim=1)
        v_next = torch.cat([values[:, 1:], values[:, -1:]], dim=1)
        feats = torch.stack([values, v_prev, v_next, pos], dim=-1)  # [B, N, 4]
        h = torch.cat(
            [latent.unsqueeze(1).expand(bsz, n, self.latent_dim), feats],
            dim=-1,
        )
        h = self.in_proj(h)
        h = h + self.swiglu(self.norm(h))
        d = self.out_proj(h)  # [B, N, 3] (factor 4) or [B, N, 1] (factor 2)
        if self.factor == 2:
            d0 = d.squeeze(-1)
            children = torch.stack([values - d0, values + d0], dim=-1)
        else:
            d_mid, d_left, d_right = d.unbind(dim=-1)
            children = torch.stack(
                [
                    values - d_mid - d_left,
                    values - d_mid + d_left,
                    values + d_mid - d_right,
                    values + d_mid + d_right,
                ],
                dim=-1,
            )
        return children.reshape(bsz, self.factor * n)


class TrendHead(nn.Module):
    """One-shot trend + residual head, exported as its own ONNX model.

    Emits the full 64-point curve in a single call, decomposed as a
    low-frequency trend plus a per-point residual, instead of the
    refiner's repeated splitting:

    - Trend: a cosine basis (K = 7, phi_k(t) = cos(pi * k * t) on
      t_j = (j + 0.5) / 64). Coefficients come from a small MLP on
      the latent and are projected so the trend's four chunk means
      equal the encoder levels L = cumsum(mu) exactly. The trend
      carries horizon-wide shape (gradient, slow waves); its highest
      basis component has a period of ~21 points, so it cannot
      express point-level jitter.
    - Residual: a per-point MLP over the 64 points. Each point
      sees the latent, its parent chunk's level with the two
      neighbouring levels (edge-replicated), local-coordinate
      features (u - 0.5, t - 0.5, then sin/cos(2 pi k u) for
      k = 1..fourier_k, u the in-chunk coordinate, t the position
      in the horizon), and the last TAIL_LEN raw normalized
      prefix values (the tail, expressed in the head's output
      frame: prefix values minus the tail reference the targets
      are centered by). The raw per-point output is projected to
      zero mean within each 16-point parent chunk, so the
      residual cannot move chunk means. The tail only conditions
      the per-point values; it cannot move chunk means either.

    The trend's chunk means are L and the residual's chunk means
    are 0, so the composed curve's chunk means equal L exactly:
    the head changes shape only and cannot move the encoder's
    chunk means, the same guarantee the refiner's pair-mean
    conservation gave, one level up. Values only, no distribution:
    the band stays the encoder's 4-chunk sigma.
    """

    NUM_POINTS = 64
    NUM_CHUNKS = 4
    CHUNK_LEN = 16
    N_BASIS = 7
    TAIL_LEN = 64

    def __init__(
        self, latent_dim: int = 128, hidden_dim: int = 128, fourier_k: int = 1
    ) -> None:
        super().__init__()
        if not 0 <= fourier_k <= 4:  # k=8 is Nyquist for 16-point chunks (cos == 0)
            raise ValueError(f"fourier_k must be in 0..4, got {fourier_k}")
        self.fourier_k = fourier_k
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # Cosine basis on the fixed 64-point grid, its chunk means M,
        # and G = (M M^T)^-1 for the anchoring projection.
        t = (torch.arange(self.NUM_POINTS, dtype=torch.float32) + 0.5) / self.NUM_POINTS
        k = torch.arange(self.N_BASIS, dtype=torch.float32)
        phi = torch.cos(math.pi * t.unsqueeze(1) * k.unsqueeze(0))  # [64, 7]
        m = phi.view(self.NUM_CHUNKS, self.CHUNK_LEN, self.N_BASIS).mean(dim=1)
        g = torch.linalg.inv(m @ m.T)  # [4, 4]
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("chunk_basis_mean", m, persistent=False)
        self.register_buffer("chunk_gram_inv", g, persistent=False)

        # Chunk index with edge-replicated neighbours, for the
        # residual MLP's per-chunk level features.
        cidx = torch.arange(self.NUM_CHUNKS)
        self.register_buffer(
            "idx_prev_chunk", (cidx - 1).clamp(min=0), persistent=False
        )
        self.register_buffer(
            "idx_next_chunk",
            (cidx + 1).clamp(max=self.NUM_CHUNKS - 1),
            persistent=False,
        )

        # Per-point local features for the residual MLP: the
        # in-chunk coordinate u = (n + 0.5) / CHUNK_LEN of each of
        # the 64 points (n the point's index within its chunk),
        # as [u - 0.5, t - 0.5, sin(2 pi u), cos(2 pi u)], and the parent
        # chunk index of each point.
        pts = torch.arange(self.NUM_POINTS)
        local = (pts % self.CHUNK_LEN).to(torch.float32)
        u = (local + 0.5) / self.CHUNK_LEN
        # sin/cos(2 pi k u) for k = 1..fourier_k (k = 1: one harmonic)
        # t = (n + 0.5) / 64: position over the whole horizon, so
        # chunks with identical levels are not forced to the same shape
        t = (pts.to(torch.float32) + 0.5) / self.NUM_POINTS
        feats = [u - 0.5, t - 0.5]
        for kk in range(1, fourier_k + 1):
            feats += [torch.sin(2.0 * math.pi * kk * u), torch.cos(2.0 * math.pi * kk * u)]
        pos_feat = torch.stack(feats, dim=-1)  # [64, 2 + 2 fourier_k]
        n_pos = pos_feat.shape[-1]
        self.register_buffer("pos_feat", pos_feat, persistent=False)
        self.register_buffer(
            "chunk_of_point", pts // self.CHUNK_LEN, persistent=False
        )

        # Trend coefficient MLP on the latent only.
        trend_dim = latent_dim // 2
        self.trend_norm = RMSNorm(latent_dim)
        self.trend_fc1 = nn.Linear(latent_dim, trend_dim, bias=True)
        self.trend_fc2 = nn.Linear(trend_dim, self.N_BASIS, bias=True)

        # Residual per-point MLP (weight-shared across points):
        # latent ++ [L_c, L_prev, L_next] ++ pos features ++ tail.
        # Split into a shared Linear over the latent_dim + TAIL_LEN
        # point-constant features (latent ++ tail, computed once per
        # row) and a per-point Linear over the 3 + n_pos varying ones
        # (n_pos = 2 + 2 * fourier_k); bias-free, so the
        # sum equals one Linear over the concatenation.
        self.res_in_shared = nn.Linear(
            latent_dim + self.TAIL_LEN, hidden_dim, bias=False
        )
        self.res_in_pt = nn.Linear(3 + n_pos, hidden_dim, bias=False)
        self.res_norm = RMSNorm(hidden_dim)
        self.res_swiglu = SwiGLU(hidden_dim, hidden_dim * 2, dropout=0.0)
        self.res_out = nn.Linear(hidden_dim, 1, bias=True)
        # Zero-init so an untrained head's residual is 0 (the curve
        # is then the anchored trend alone).
        with torch.no_grad():
            self.res_out.weight.zero_()
            self.res_out.bias.zero_()

    def forward(
        self,
        latent: torch.Tensor,
        mu: torch.Tensor,
        tail: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            latent: [B, latent_dim] encoder latent
            mu: [B, 4] encoder per-chunk mean deltas
            tail: [B, TAIL_LEN] last raw normalized prefix values
                minus the tail reference, in the output frame. Prefixes
                shorter than TAIL_LEN are front-padded by repeating the
                first value (as in training), not with zeros.
        Returns:
            (values, trend, residual): values [B, 64] composed curve
            (chunk mean levels relative to the input tail mean),
            trend [B, 64] its low-frequency component, residual
            [B, 64] the per-point component (zero mean within each
            parent chunk), with values == trend + residual exactly.
        """
        bsz = latent.shape[0]
        levels = torch.cumsum(mu, dim=1)  # [B, 4]

        # Trend: project the raw coefficients onto the constraint
        # that the trend's chunk means equal the encoder levels.
        a_raw = self.trend_fc2(
            F.silu(self.trend_fc1(self.trend_norm(latent)))
        )  # [B, 7]
        m = self.chunk_basis_mean
        a = a_raw + (levels - a_raw @ m.T) @ self.chunk_gram_inv.T @ m
        trend = a @ self.phi.T  # [B, 64]

        # Residual: per-point MLP. Each point's features are the
        # latent, its parent chunk's level with the two neighbours
        # (edge-replicated), the local-coordinate features, and the
        # tail. The raw output is projected to zero mean within
        # each parent chunk, so the residual cannot move chunk
        # means.
        cop = self.chunk_of_point
        pt_feats = torch.cat(
            [
                levels[:, cop].unsqueeze(-1),
                levels[:, self.idx_prev_chunk[cop]].unsqueeze(-1),
                levels[:, self.idx_next_chunk[cop]].unsqueeze(-1),
                self.pos_feat.unsqueeze(0).expand(bsz, self.NUM_POINTS, -1),
            ],
            dim=-1,
        )  # [B, 64, 3 + 2 + 2*fourier_k]
        const = torch.cat([latent, tail], dim=-1)  # [B, latent_dim + TAIL_LEN]
        h = self.res_in_shared(const).unsqueeze(1) + self.res_in_pt(pt_feats)
        h = self.res_swiglu(self.res_norm(h))
        r = self.res_out(h).squeeze(-1)  # [B, 64]
        r = r.view(bsz, self.NUM_CHUNKS, self.CHUNK_LEN)
        r = r - r.mean(dim=-1, keepdim=True)
        r = r.reshape(bsz, self.NUM_POINTS)

        values = trend + r
        return values, trend, r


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
        "env_lo": {0: "batch_size"},
        "env_hi": {0: "batch_size"},
        "latent": {0: "batch_size"},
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
        ),
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["x", "mask", "last_idx", "in_steps", "horizon_steps"],
        output_names=["mu", "sigma", "env_lo", "env_hi", "latent"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )


def export_refiner_onnx(
    refiner: RefinerModel,
    output_path: str | Path,
) -> None:
    """Exports the refiner with a dynamic chunk-count axis.

    Inputs: latent [B, latent_dim], values [B, N], pos [B, N].
    Output: values [B, factor * N]. N is dynamic, so the same file
    serves every refinement step (factor 4: 4 -> 16 -> 64;
    factor 2: 4 -> 8 -> 16 -> 32 -> 64).
    """
    refiner.eval()
    device = next(refiner.parameters()).device
    dummy_latent = torch.randn(1, refiner.latent_dim, device=device)
    dummy_values = torch.randn(1, 4, device=device)
    dummy_pos = torch.tensor([[0.125, 0.375, 0.625, 0.875]], device=device)
    torch.onnx.export(
        refiner,
        (dummy_latent, dummy_values, dummy_pos),
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["latent", "values_in", "pos"],
        output_names=["values"],
        dynamic_axes={
            "latent": {0: "batch_size"},
            "values_in": {0: "batch_size", 1: "num_chunks"},
            "pos": {0: "batch_size", 1: "num_chunks"},
            "values": {0: "batch_size", 1: "num_values"},
        },
        dynamo=False,
    )


def export_head_onnx(
    head: TrendHead,
    output_path: str | Path,
) -> None:
    """Exports the one-shot trend + residual head.

    Inputs: latent [B, latent_dim], mu [B, 4], tail [B, TAIL_LEN].
    Outputs: values, trend, residual, each [B, 64]. The point axis
    is static (the 64-point grid is a contract constant); only the
    batch axis is dynamic. One call replaces the refiner's chain.
    """
    head.eval()
    device = next(head.parameters()).device
    dummy_latent = torch.randn(1, head.latent_dim, device=device)
    dummy_mu = torch.randn(1, head.NUM_CHUNKS, device=device)
    dummy_tail = torch.randn(1, head.TAIL_LEN, device=device)
    torch.onnx.export(
        head,
        (dummy_latent, dummy_mu, dummy_tail),
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["latent", "mu", "tail"],
        output_names=["values", "trend", "residual"],
        dynamic_axes={
            "latent": {0: "batch_size"},
            "mu": {0: "batch_size"},
            "tail": {0: "batch_size"},
            "values": {0: "batch_size"},
            "trend": {0: "batch_size"},
            "residual": {0: "batch_size"},
        },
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


