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
    backward_warp,
    extract_central_pair,
)


def _conv_gelu_stage(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    """Two-layer 3x3 Conv-GELU block shared across PyramidStem and decoder stages."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, stride, 1),
        nn.GELU(),
        nn.Conv2d(out_ch, out_ch, 3, 1, 1),
        nn.GELU(),
    )


def _extrapolate_outer_flows(flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extrapolate constant-velocity flows F_{t->-1} and F_{t->2} without t=0/1 singularities."""
    f_t0, f_t1 = flow[:, :2], flow[:, 2:4]
    return 2.0 * f_t0 - f_t1, 2.0 * f_t1 - f_t0


class _FlowMaskHead(nn.Module):
    """RIFE-style 4x internally downsampled residual head predicting (flow[4], mask_res[1])."""

    def __init__(self, in_ch: int, hidden_ch: int, num_res: int = 2) -> None:
        super().__init__()
        mid_ch = max(8, hidden_ch // 2)
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=2, padding=1),
            nn.PReLU(mid_ch),
            nn.Conv2d(mid_ch, hidden_ch, kernel_size=3, stride=2, padding=1),
            nn.PReLU(hidden_ch),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=1, padding=1),
                    nn.PReLU(hidden_ch),
                    nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=1, padding=1),
                )
                for _ in range(num_res)
            ]
        )
        self.act = nn.PReLU(hidden_ch)
        self.up_head = nn.ConvTranspose2d(hidden_ch, 5, kernel_size=4, stride=4, padding=0)
        nn.init.normal_(self.up_head.weight, std=1e-3)
        if self.up_head.bias is not None:
            nn.init.zeros_(self.up_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.down(x)
        for blk in self.blocks:
            feat = self.act(feat + blk(feat))
        out = self.up_head(feat).float()
        return out[:, :4] * 4.0, out[:, 4:5]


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
    """Hybrid CNN + Shifted-Window Cross-Frame Attention Transformer with coarse-to-fine flow."""

    supports_arbitrary_t: bool = True
    supports_flow: bool = True

    def __init__(self, context_frames: int = 4, base_channels: int | None = None) -> None:
        super().__init__(context_frames=context_frames, base_channels=base_channels)
        c = base_channels if base_channels is not None else 48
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

        # Outer-frame temporal projection for K=4 at s1 decoder (omitted for K=2).
        if context_frames == 4:
            o1 = c1 // 2
            self.outer_proj_s1: nn.Module | None = nn.Sequential(
                nn.Conv2d(c1 * 2, o1, kernel_size=1),
                nn.GELU(),
            )
        else:
            o1 = 0
            self.outer_proj_s1 = None

        # Normalized compact Transformer motion cues so RGB flow estimation is never drowned out.
        cue3 = max(8, c // 2)
        cue2 = max(8, c // 3)
        self.q3_cue = nn.Sequential(nn.GroupNorm(1, c3), nn.Conv2d(c3, cue3, kernel_size=1))
        self.q2_cue = nn.Sequential(nn.GroupNorm(1, c2), nn.Conv2d(c2, cue2, kernel_size=1))

        in_s3_rgb = 13 if context_frames == 4 else 7
        in_ref_rgb = 24 if context_frames == 4 else 18

        # Coarse-to-fine optical flow & occlusion mask residual heads at H/8, H/4, H/2.
        self.flow_head_s3 = _FlowMaskHead(in_s3_rgb + cue3, hidden_ch=c * 4)
        self.dec_s2 = _conv_gelu_stage(c3 + c2, c2, stride=1)
        self.flow_head_s2 = _FlowMaskHead(in_ref_rgb + cue2, hidden_ch=c * 3)
        self.dec_s1 = _conv_gelu_stage(c2 + c1 * 2 + 5 + o1, c1, stride=1)
        self.flow_head_s1 = _FlowMaskHead(in_ref_rgb, hidden_ch=c * 2)

        # Full-resolution synthesis decoder outputting [delta_rgb (3), res_gate_logit (1)].
        s0_in_ch = c1 + c0 * 2 + 17 + (6 if context_frames == 4 else 0)
        self.dec_s0 = nn.Sequential(
            _conv_gelu_stage(s0_in_ch, c0, stride=1),
            nn.Conv2d(c0, 4, kernel_size=3, padding=1),
        )

    def _warp_all_k(self, feat_k: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Backward-warp all K frames of `feat_k` (B, K, C, H, W) using 4-ch `flow`."""
        b, k, c, h, w = feat_k.shape
        if k == 2:
            flows_k = torch.stack((flow[:, :2], flow[:, 2:4]), dim=1)
        else:
            fm1, fp2 = _extrapolate_outer_flows(flow)
            flows_k = torch.stack((fm1, flow[:, :2], flow[:, 2:4], fp2), dim=1)
        warped = backward_warp(feat_k.reshape(b * k, c, h, w), flows_k.reshape(b * k, 2, h, w))
        return warped.reshape(b, k, c, h, w)

    def encode_context(
        self, padded_anchors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract shared CNN pyramids [H, H/2, H/4, H/8] across all K anchor frames once."""
        self._validate_padded_anchors(padded_anchors)
        b, k, c, h, w = padded_anchors.shape
        f0, f1, f2, f3 = self.stem(padded_anchors.reshape(b * k, c, h, w))
        f0_k = f0.reshape(b, k, -1, h, w)
        f1_k = f1.reshape(b, k, -1, h // 2, w // 2)
        f2_k = f2.reshape(b, k, -1, h // 4, w // 4) + self.slot_embed_s2.to(dtype=f2.dtype)
        f3_k = f3.reshape(b, k, -1, h // 8, w // 8) + self.slot_embed_s3.to(dtype=f3.dtype)
        return f0_k, f1_k, f2_k, f3_k

    def _validate_cached_context(
        self, cached_context: Any, padded_anchors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not isinstance(cached_context, tuple) or len(cached_context) != 4:
            raise ValueError("Invalid EMAVFINet cached_context: expected 4-tuple")
        f0_k, f1_k, f2_k, f3_k = cached_context
        b, k, _, h, w = padded_anchors.shape
        c = self._base_c
        expected = (
            (f0_k, (b, k, c, h, w)),
            (f1_k, (b, k, c * 2, h // 2, w // 2)),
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
        return f0_k, f1_k, f2_k, f3_k

    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        f0_k, f1_k, f2_k, f3_k = (
            self._validate_cached_context(cached_context, padded_anchors)
            if cached_context is not None
            else self.encode_context(padded_anchors)
        )
        b = padded_anchors.shape[0]
        dtype = f3_k.dtype
        device = f3_k.device

        t_emb = self.t_embed(t).to(dtype=dtype)
        w_t = t.to(device=device, dtype=dtype).view(b, 1, 1, 1)
        t_clamped = t.to(device=device, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
        base_logit = torch.logit(1.0 - t_clamped).view(b, 1, 1, 1)

        f3_0, f3_1 = extract_central_pair(f3_k)
        q3 = (1.0 - w_t) * f3_0 + w_t * f3_1
        for blk in self.attn_s3:
            q3 = blk(q3, f3_k, t_emb)

        i0, i1 = extract_central_pair(padded_anchors)
        i0_s2 = F.interpolate(i0, scale_factor=0.5, mode="bilinear", align_corners=False)
        i1_s2 = F.interpolate(i1, scale_factor=0.5, mode="bilinear", align_corners=False)
        i0_s4 = F.interpolate(i0_s2, scale_factor=0.5, mode="bilinear", align_corners=False)
        i1_s4 = F.interpolate(i1_s2, scale_factor=0.5, mode="bilinear", align_corners=False)
        i0_s8 = F.interpolate(i0_s4, scale_factor=0.5, mode="bilinear", align_corners=False)
        i1_s8 = F.interpolate(i1_s4, scale_factor=0.5, mode="bilinear", align_corners=False)

        if self.context_frames == 4:
            im1, i2 = padded_anchors[:, 0], padded_anchors[:, 3]
            im1_s2 = F.interpolate(im1, scale_factor=0.5, mode="bilinear", align_corners=False)
            i2_s2 = F.interpolate(i2, scale_factor=0.5, mode="bilinear", align_corners=False)
            im1_s4 = F.interpolate(im1_s2, scale_factor=0.5, mode="bilinear", align_corners=False)
            i2_s4 = F.interpolate(i2_s2, scale_factor=0.5, mode="bilinear", align_corners=False)
            im1_s8 = F.interpolate(im1_s4, scale_factor=0.5, mode="bilinear", align_corners=False)
            i2_s8 = F.interpolate(i2_s4, scale_factor=0.5, mode="bilinear", align_corners=False)
        else:
            im1 = i2 = im1_s2 = i2_s2 = im1_s4 = i2_s4 = im1_s8 = i2_s8 = None

        # H/8 flow & mask residual estimation using clean RGB + normalized Transformer cue.
        fh3_parts = [i0_s8, i1_s8]
        if im1_s8 is not None and i2_s8 is not None:
            fh3_parts.extend((im1_s8, i2_s8))
        fh3_parts.extend((w_t.expand(b, 1, q3.shape[-2], q3.shape[-1]), self.q3_cue(q3)))
        fh3_in = torch.cat(fh3_parts, dim=1)
        del fh3_parts, i0_s8, i1_s8, im1_s8, i2_s8
        flow_3, mask_res_3 = self.flow_head_s3(fh3_in)
        del fh3_in

        # Transition H/8 -> H/4 + warp all K f2_k features before attn_s2.
        flow_2_init = F.interpolate(flow_3, scale_factor=2.0, mode="bilinear", align_corners=False)
        flow_2_init = flow_2_init * 2.0
        mask_res_2_init = F.interpolate(
            mask_res_3, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        del flow_3, mask_res_3

        wf2_k = self._warp_all_k(f2_k, flow_2_init)
        wf2_0, wf2_1 = extract_central_pair(wf2_k)
        mask_2_init = torch.sigmoid(base_logit + mask_res_2_init).to(dtype=dtype)
        q2 = mask_2_init * wf2_0 + (1.0 - mask_2_init) * wf2_1
        del mask_2_init, wf2_0, wf2_1

        for blk in self.attn_s2:
            q2 = blk(q2, wf2_k, t_emb)
        del wf2_k

        w0_s4 = backward_warp(i0_s4, flow_2_init[:, :2])
        w1_s4 = backward_warp(i1_s4, flow_2_init[:, 2:4])
        fh2_parts = [i0_s4, i1_s4, w0_s4, w1_s4]
        if im1_s4 is not None and i2_s4 is not None:
            fm1_s4, fp2_s4 = _extrapolate_outer_flows(flow_2_init)
            fh2_parts.extend((backward_warp(im1_s4, fm1_s4), backward_warp(i2_s4, fp2_s4)))
            del fm1_s4, fp2_s4
        fh2_parts.extend(
            (
                w_t.expand(b, 1, q2.shape[-2], q2.shape[-1]),
                flow_2_init.to(dtype=dtype),
                mask_res_2_init.to(dtype=dtype),
                self.q2_cue(q2),
            )
        )
        fh2_in = torch.cat(fh2_parts, dim=1)
        del fh2_parts, w0_s4, w1_s4, i0_s4, i1_s4, im1_s4, i2_s4
        dflow_2, dmask_2 = self.flow_head_s2(fh2_in)
        del fh2_in
        flow_2 = flow_2_init + dflow_2
        mask_res_2 = mask_res_2_init + dmask_2
        del flow_2_init, mask_res_2_init, dflow_2, dmask_2

        q3_up = F.interpolate(q3, scale_factor=2.0, mode="bilinear", align_corners=False)
        del q3
        d2 = self.dec_s2(torch.cat((q3_up, q2), dim=1))
        del q3_up, q2

        # Transition H/4 -> H/2.
        flow_1_init = F.interpolate(flow_2, scale_factor=2.0, mode="bilinear", align_corners=False)
        flow_1_init = flow_1_init * 2.0
        mask_res_1_init = F.interpolate(
            mask_res_2, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        del flow_2, mask_res_2

        wf1_k = self._warp_all_k(f1_k, flow_1_init)
        wf1_0, wf1_1 = extract_central_pair(wf1_k)
        d2_up = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        del d2
        d1_parts = [
            d2_up,
            wf1_0,
            wf1_1,
            flow_1_init.to(dtype=dtype),
            mask_res_1_init.to(dtype=dtype),
        ]
        if self.outer_proj_s1 is not None:
            d1_parts.append(self.outer_proj_s1(torch.cat((wf1_k[:, 0], wf1_k[:, 3]), dim=1)))
        del wf1_k, wf1_0, wf1_1
        d1_in = torch.cat(d1_parts, dim=1)
        del d1_parts, d2_up
        d1 = self.dec_s1(d1_in)
        del d1_in

        w0_s2 = backward_warp(i0_s2, flow_1_init[:, :2])
        w1_s2 = backward_warp(i1_s2, flow_1_init[:, 2:4])
        fh1_parts = [i0_s2, i1_s2, w0_s2, w1_s2]
        if im1_s2 is not None and i2_s2 is not None:
            fm1_s2, fp2_s2 = _extrapolate_outer_flows(flow_1_init)
            fh1_parts.extend((backward_warp(im1_s2, fm1_s2), backward_warp(i2_s2, fp2_s2)))
            del fm1_s2, fp2_s2
        fh1_parts.extend(
            (
                w_t.expand(b, 1, d1.shape[-2], d1.shape[-1]),
                flow_1_init.to(dtype=dtype),
                mask_res_1_init.to(dtype=dtype),
            )
        )
        fh1_in = torch.cat(fh1_parts, dim=1)
        del fh1_parts, w0_s2, w1_s2, i0_s2, i1_s2, im1_s2, i2_s2
        dflow_1, dmask_1 = self.flow_head_s1(fh1_in)
        del fh1_in
        flow_1 = flow_1_init + dflow_1
        mask_res_1 = mask_res_1_init + dmask_1
        del flow_1_init, mask_res_1_init, dflow_1, dmask_1

        # Transition H/2 -> full resolution H.
        flow = F.interpolate(flow_1, scale_factor=2.0, mode="bilinear", align_corners=False) * 2.0
        mask_res = F.interpolate(mask_res_1, scale_factor=2.0, mode="bilinear", align_corners=False)
        del flow_1, mask_res_1

        f0_0, f0_1 = extract_central_pair(f0_k)

        w0 = backward_warp(torch.cat((i0, f0_0), dim=1), flow[:, :2])
        w_i0, wf0_0 = w0[:, :3], w0[:, 3:]
        del w0

        w1 = backward_warp(torch.cat((i1, f0_1), dim=1), flow[:, 2:4])
        w_i1, wf0_1 = w1[:, :3], w1[:, 3:]
        del w1

        mask = torch.sigmoid(base_logit + mask_res).to(dtype=i0.dtype)
        del mask_res
        warped_blend = mask * w_i0 + (1.0 - mask) * w_i1
        flow_cast = flow.to(dtype=i0.dtype)

        d1_up = F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False)
        del d1
        s0_parts = [
            d1_up,
            wf0_0,
            wf0_1,
            w_i0,
            w_i1,
            warped_blend,
            (w_i0 - w_i1).abs(),
            flow_cast,
            mask,
        ]
        if self.context_frames == 4:
            fm1, fp2 = _extrapolate_outer_flows(flow)
            s0_parts.append(backward_warp(padded_anchors[:, 0], fm1))
            s0_parts.append(backward_warp(padded_anchors[:, 3], fp2))
            del fm1, fp2
        del flow, d1_up, wf0_0, wf0_1, w_i0, w_i1

        s0_cat = torch.cat(s0_parts, dim=1)
        del s0_parts
        raw0 = self.dec_s0(s0_cat)
        del s0_cat

        delta_rgb = raw0[:, :3]
        res_gate = raw0[:, 3:4]
        out_frame = warped_blend + torch.sigmoid(res_gate) * delta_rgb
        del raw0, delta_rgb, res_gate, warped_blend

        return ModelOutput(
            frames=out_frame.unsqueeze(1),
            flows=flow_cast.unsqueeze(1),
            masks=mask.unsqueeze(1),
        )
