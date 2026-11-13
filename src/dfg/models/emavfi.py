"""EMA-VFI-style Hybrid Cross-Frame Windowed Attention Transformer for 4x VFI."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dfg.models.base import (
    BaseFrameGenerator,
    ModelOutput,
    TimestepEmbedding,
    extract_central_pair,
    linear_blend_anchor,
)


def _conv_gelu_stage(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    """Two-layer 3x3 Conv-GELU block shared across PyramidStem and decoder stages."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, stride, 1),
        nn.GELU(),
        nn.Conv2d(out_ch, out_ch, 3, 1, 1),
        nn.GELU(),
    )


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition (B, H, W, C) into (B * nH * nW, window_size * window_size, C)."""
    b, h, w, c = x.shape
    if h % window_size != 0 or w % window_size != 0:
        raise ValueError(
            f"Spatial dimensions {(h, w)} must be divisible by window_size={window_size}"
        )
    nh, nw = h // window_size, w // window_size
    x = x.view(b, nh, window_size, nw, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(b * nh * nw, window_size * window_size, c)


def _window_reverse(
    windows: torch.Tensor,
    window_size: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Reverse (B * nH * nW, window_size * window_size, C) back to (B, H, W, C)."""
    nh, nw = height // window_size, width // window_size
    b = windows.shape[0] // (nh * nw)
    x = windows.view(b, nh, nw, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(b, height, width, -1)


def _axis_slices(window_size: int, shift: int) -> tuple[slice, ...]:
    if shift <= 0:
        return (slice(None),)
    return (
        slice(0, -window_size),
        slice(-window_size, -shift),
        slice(-shift, None),
    )


def _compute_shifted_attn_mask(
    height: int,
    width: int,
    window_size: int,
    shift_h: int,
    shift_w: int,
    context_frames: int,
    device: torch.device,
) -> torch.Tensor:
    """Create Swin-style attention mask blocking attention across cyclic image wraps."""
    img_mask = torch.zeros((1, height, width, 1), device=device)
    cnt = 0
    for h_s in _axis_slices(window_size, shift_h):
        for w_s in _axis_slices(window_size, shift_w):
            img_mask[:, h_s, w_s, :] = cnt
            cnt += 1

    mask_windows = _window_partition(img_mask, window_size).squeeze(-1)  # (nWin, ws*ws)
    attn_diff = mask_windows.unsqueeze(2) - mask_windows.unsqueeze(1)  # (nWin, ws*ws, ws*ws)
    attn_mask = attn_diff.masked_fill(attn_diff != 0, float("-inf")).masked_fill(
        attn_diff == 0, 0.0
    )
    return attn_mask.repeat(1, 1, context_frames)  # (nWin, ws*ws, K*ws*ws)


class WindowCrossFrameBlock(nn.Module):
    """Shifted-window cross-frame attention conditioned on timestep embedding via AdaLN."""

    rel_pos_index: torch.Tensor

    def __init__(
        self,
        dim: int,
        num_heads: int,
        t_dim: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        if not (0 <= shift_size < window_size):
            raise ValueError(
                f"Expected 0 <= shift_size < window_size={window_size}, got {shift_size}"
            )

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        # 2D relative position bias table inside each window_size x window_size neighborhood.
        self.rel_pos_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.rel_pos_bias_table, std=0.02)
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij")).flatten(1)
        rel_coords = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel_coords[:, :, 0] += window_size - 1
        rel_coords[:, :, 1] += window_size - 1
        rel_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("rel_pos_index", rel_coords.sum(-1), persistent=False)

        self.norm_q = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_kv = nn.LayerNorm(dim)
        self.adaln_q = nn.Linear(t_dim, dim * 2)

        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.out_proj = nn.Linear(dim, dim)

        self.norm_ffn = nn.LayerNorm(dim, elementwise_affine=False)
        self.adaln_ffn = nn.Linear(t_dim, dim * 2)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self._mask_cache: dict[tuple[int, int, int, int, int, str], torch.Tensor] = {}

    def extra_macs(self, inp: tuple[Any, ...], _out: Any) -> int:
        """Estimate SDPA matmul MACs (Q@K^T and P@V) for this window cross-attention block."""
        if len(inp) < 2 or not isinstance(inp[1], torch.Tensor):
            return 0
        b, k, c, h, w = inp[1].shape
        return int(2 * b * h * w * k * (self.window_size**2) * c)

    def _effective_shifts(self, height: int, width: int) -> tuple[int, int]:
        shift_h = 0 if height <= self.window_size else self.shift_size
        shift_w = 0 if width <= self.window_size else self.shift_size
        return shift_h, shift_w

    def _get_attn_mask(
        self,
        height: int,
        width: int,
        shift_h: int,
        shift_w: int,
        context_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if shift_h == 0 and shift_w == 0:
            return None
        key = (height, width, shift_h, shift_w, context_frames, str(device))
        mask = self._mask_cache.get(key)
        if mask is None:
            mask = _compute_shifted_attn_mask(
                height, width, self.window_size, shift_h, shift_w, context_frames, device
            )
            if len(self._mask_cache) > 16:
                self._mask_cache.clear()
            self._mask_cache[key] = mask
        return mask.to(dtype=dtype)

    def forward(
        self,
        q_map: torch.Tensor,
        kv_frames: torch.Tensor,
        t_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-attend query map (B, C, H, W) to K frame maps (B, K, C, H, W)."""
        b, k, c, h, w = kv_frames.shape
        ws = self.window_size
        shift_h, shift_w = self._effective_shifts(h, w)

        q_hw = q_map.permute(0, 2, 3, 1)  # (B, H, W, C)
        kv_hw = kv_frames.permute(0, 1, 3, 4, 2)  # (B, K, H, W, C)

        scale_q, shift_q = self.adaln_q(t_emb).chunk(2, dim=-1)
        q_norm = self.norm_q(q_hw) * (1.0 + scale_q[:, None, None, :]) + shift_q[:, None, None, :]
        kv_norm = self.norm_kv(kv_hw)

        if shift_h > 0 or shift_w > 0:
            q_norm = torch.roll(q_norm, shifts=(-shift_h, -shift_w), dims=(1, 2))
            kv_norm = torch.roll(kv_norm, shifts=(-shift_h, -shift_w), dims=(2, 3))

        q_win = _window_partition(q_norm, ws)  # (B*nWin, ws*ws, C)
        n_win = q_win.shape[0] // b
        kv_win = _window_partition(kv_norm.reshape(b * k, h, w, c), ws)  # (B*K*nWin, ws*ws, C)
        kv_win = (
            kv_win.view(b, k, n_win, ws * ws, c)
            .permute(0, 2, 1, 3, 4)
            .reshape(b * n_win, k * ws * ws, c)
        )

        # Keep 5D (B, nWin, num_heads, L, head_dim) so masks & relative biases broadcast across B.
        q_heads = (
            self.q_proj(q_win)
            .view(b, n_win, ws * ws, self.num_heads, self.head_dim)
            .transpose(2, 3)
        )
        k_heads, v_heads = (
            self.kv_proj(kv_win)
            .view(b, n_win, k * ws * ws, 2, self.num_heads, self.head_dim)
            .permute(3, 0, 1, 4, 2, 5)
            .unbind(0)
        )

        rel_bias = (
            self.rel_pos_bias_table[self.rel_pos_index.view(-1)]
            .view(ws * ws, ws * ws, self.num_heads)
            .permute(2, 0, 1)
            .to(dtype=q_heads.dtype)
            .repeat(1, 1, k)
            .view(1, 1, self.num_heads, ws * ws, k * ws * ws)
        )
        shifted_mask = self._get_attn_mask(h, w, shift_h, shift_w, k, q_map.device, q_heads.dtype)
        attn_bias = (
            rel_bias
            if shifted_mask is None
            else shifted_mask.view(1, n_win, 1, ws * ws, k * ws * ws) + rel_bias
        )

        attn_out = F.scaled_dot_product_attention(q_heads, k_heads, v_heads, attn_mask=attn_bias)
        attn_out = attn_out.transpose(2, 3).reshape(b * n_win, ws * ws, c)
        attn_out = self.out_proj(attn_out)

        attn_hw = _window_reverse(attn_out, ws, h, w)
        if shift_h > 0 or shift_w > 0:
            attn_hw = torch.roll(attn_hw, shifts=(shift_h, shift_w), dims=(1, 2))

        x_hw = q_hw + attn_hw
        scale_f, shift_f = self.adaln_ffn(t_emb).chunk(2, dim=-1)
        f_norm = self.norm_ffn(x_hw) * (1.0 + scale_f[:, None, None, :]) + shift_f[:, None, None, :]
        x_hw = x_hw + self.ffn(f_norm)
        return x_hw.permute(0, 3, 1, 2).contiguous()


class PyramidStem(nn.Module):
    """Shared 4-stage CNN encoder extracting features at [H, H/2, H/4, H/8]."""

    def __init__(self, dims: tuple[int, int, int, int]) -> None:
        super().__init__()
        c0, c1, c2, c3 = dims
        self.s0 = _conv_gelu_stage(3, c0, stride=1)
        self.s1 = _conv_gelu_stage(c0, c1, stride=2)
        self.s2 = _conv_gelu_stage(c1, c2, stride=2)
        self.s3 = _conv_gelu_stage(c2, c3, stride=2)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f0 = self.s0(x)
        f1 = self.s1(f0)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        return f0, f1, f2, f3


class EMAVFINet(BaseFrameGenerator):
    """Hybrid CNN + Shifted-Window Cross-Frame Attention Transformer for 4x VFI."""

    supports_arbitrary_t: bool = True

    def __init__(self, context_frames: int = 4, base_channels: int | None = None) -> None:
        super().__init__(context_frames=context_frames, base_channels=base_channels)
        c = base_channels if base_channels is not None else 54
        self._base_c = c
        dims = (c, c * 2, c * 4, c * 6)
        c0, c1, c2, c3 = dims
        t_dim = c * 4

        self.t_embed = TimestepEmbedding(t_dim)
        self.stem = PyramidStem(dims)

        # Learned temporal slot embeddings added to all K context frames at H/4 and H/8.
        self.slot_embed_s2 = nn.Parameter(torch.zeros(1, context_frames, c2, 1, 1))
        self.slot_embed_s3 = nn.Parameter(torch.zeros(1, context_frames, c3, 1, 1))
        nn.init.trunc_normal_(self.slot_embed_s2, std=0.02)
        nn.init.trunc_normal_(self.slot_embed_s3, std=0.02)

        # Transformer stages at H/8 and H/4 (regular + shifted 8x8 windows).
        self.attn_s3 = nn.ModuleList(
            [
                WindowCrossFrameBlock(c3, num_heads=6, t_dim=t_dim, window_size=8, shift_size=0),
                WindowCrossFrameBlock(c3, num_heads=6, t_dim=t_dim, window_size=8, shift_size=4),
                WindowCrossFrameBlock(c3, num_heads=6, t_dim=t_dim, window_size=8, shift_size=0),
                WindowCrossFrameBlock(c3, num_heads=6, t_dim=t_dim, window_size=8, shift_size=4),
            ]
        )
        self.attn_s2 = nn.ModuleList(
            [
                WindowCrossFrameBlock(c2, num_heads=4, t_dim=t_dim, window_size=8, shift_size=0),
                WindowCrossFrameBlock(c2, num_heads=4, t_dim=t_dim, window_size=8, shift_size=4),
            ]
        )

        # Temporal skip projection at H/2 and H for K-frame alignment.
        self.skip_fuse_s1 = nn.Sequential(
            nn.Conv2d(c1 * context_frames, c1, kernel_size=1),
            nn.GELU(),
        )
        self.skip_fuse_s0 = nn.Sequential(
            nn.Conv2d(c0 * context_frames, c0, kernel_size=1),
            nn.GELU(),
        )

        # Hybrid multi-scale UNet decoder.
        self.dec_s2 = _conv_gelu_stage(c3 + c2, c2, stride=1)
        self.dec_s1 = _conv_gelu_stage(c2 + c1, c1, stride=1)
        self.dec_s0 = nn.Sequential(
            _conv_gelu_stage(c1 + c0, c0, stride=1),
            nn.Conv2d(c0, 3, 3, 1, 1),
        )

    def encode_context(
        self, padded_anchors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract shared CNN pyramids and precompute fused H/H/2 skip maps once per interval."""
        self._validate_padded_anchors(padded_anchors)
        b, k, c, h, w = padded_anchors.shape
        f0, f1, f2, f3 = self.stem(padded_anchors.reshape(b * k, c, h, w))
        skip0 = self.skip_fuse_s0(f0.reshape(b, k * self._base_c, h, w))
        skip1 = self.skip_fuse_s1(f1.reshape(b, k * self._base_c * 2, h // 2, w // 2))
        f2_k = f2.reshape(b, k, -1, h // 4, w // 4) + self.slot_embed_s2.to(dtype=f2.dtype)
        f3_k = f3.reshape(b, k, -1, h // 8, w // 8) + self.slot_embed_s3.to(dtype=f3.dtype)
        return skip0, skip1, f2_k, f3_k

    def _validate_cached_context(
        self, cached_context: Any, padded_anchors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not isinstance(cached_context, tuple) or len(cached_context) != 4:
            raise ValueError("Invalid EMAVFINet cached_context: expected 4-tuple")
        skip0, skip1, f2_k, f3_k = cached_context
        b, k, _, h, w = padded_anchors.shape
        c = self._base_c
        expected = (
            (skip0, (b, c, h, w)),
            (skip1, (b, c * 2, h // 2, w // 2)),
            (f2_k, (b, k, c * 4, h // 4, w // 4)),
            (f3_k, (b, k, c * 6, h // 8, w // 8)),
        )
        for tensor, exp in expected:
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != exp
                or tensor.device != padded_anchors.device
            ):
                raise ValueError(
                    f"Invalid EMAVFINet cached_context tensor; expected {exp} on {padded_anchors.device}"
                )
        return skip0, skip1, f2_k, f3_k

    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        skip0, skip1, f2_k, f3_k = (
            self._validate_cached_context(cached_context, padded_anchors)
            if cached_context is not None
            else self.encode_context(padded_anchors)
        )
        t_emb = self.t_embed(t).to(dtype=f3_k.dtype)
        w_t = t.to(device=f3_k.device, dtype=f3_k.dtype).view(-1, 1, 1, 1)

        f2_0, f2_1 = extract_central_pair(f2_k)
        f3_0, f3_1 = extract_central_pair(f3_k)

        q3 = (1.0 - w_t) * f3_0 + w_t * f3_1
        for blk in self.attn_s3:
            q3 = blk(q3, f3_k, t_emb)

        q2 = (1.0 - w_t) * f2_0 + w_t * f2_1
        for blk in self.attn_s2:
            q2 = blk(q2, f2_k, t_emb)

        d2 = F.interpolate(q3, scale_factor=2.0, mode="bilinear", align_corners=False)
        d2 = self.dec_s2(torch.cat((d2, q2), dim=1))

        d1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        d1 = self.dec_s1(torch.cat((d1, skip1), dim=1))

        d0 = F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False)
        delta_rgb = self.dec_s0(torch.cat((d0, skip0), dim=1))

        out_frame = linear_blend_anchor(padded_anchors, t) + delta_rgb
        return ModelOutput(frames=out_frame.unsqueeze(1))
