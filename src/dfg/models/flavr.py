"""FLAVR-style Flow-Free (2+1)D Spatiotemporal 3D U-Net for single-shot 4x VFI."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dfg.models.base import (
    BaseFrameGenerator,
    ModelOutput,
    extract_central_pair,
    linear_blend_interval,
    pad_to_multiple,
    unpad,
)


class STChannelGate(nn.Module):
    """Spatiotemporal squeeze-and-excitation channel gating."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class Factorized3DResBlock(nn.Module):
    """Factorized (2+1)D residual block: spatial (1,3,3) + temporal (3,1,1) + ST gating."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.spatial = nn.Conv3d(in_ch, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.act1 = nn.GELU()
        self.temporal = nn.Conv3d(out_ch, out_ch, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.act2 = nn.GELU()
        self.gate = STChannelGate(out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = self.act1(self.spatial(x))
        h = self.gate(self.act2(self.temporal(h)))
        return h + residual


class SpatialDown3D(nn.Module):
    """Spatial 2x downsampling while preserving temporal dimension T=K."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_ch,
            out_ch,
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class SpatialUp3D(nn.Module):
    """Trilinear-preserving spatial 2x upsampling keeping temporal dimension T=K unchanged."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = nn.Conv3d(in_ch, out_ch, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, scale_factor=(1.0, 2.0, 2.0), mode="trilinear", align_corners=False)
        return self.act(self.proj(up))


class FLAVRNet(BaseFrameGenerator):
    """Flow-Free (2+1)D Spatiotemporal 3D U-Net predicting [0.25, 0.50, 0.75] in one shot."""

    supports_arbitrary_t: bool = False

    def __init__(self, context_frames: int = 4, base_channels: int | None = None) -> None:
        super().__init__(context_frames=context_frames, base_channels=base_channels)
        c = base_channels if base_channels is not None else 60
        c1, c2, c3, c4 = c, c * 2, c * 4, c * 6

        self.stem = nn.Sequential(
            nn.Conv3d(3, c1, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.GELU(),
            Factorized3DResBlock(c1, c1),
        )

        # 4-stage spatial encoder preserving T=K.
        self.enc1 = nn.Sequential(SpatialDown3D(c1, c2), Factorized3DResBlock(c2, c2))
        self.enc2 = nn.Sequential(SpatialDown3D(c2, c3), Factorized3DResBlock(c3, c3))
        self.enc3 = nn.Sequential(SpatialDown3D(c3, c4), Factorized3DResBlock(c4, c4))

        self.bottleneck = nn.Sequential(
            Factorized3DResBlock(c4, c4),
            Factorized3DResBlock(c4, c4),
        )

        # Symmetric 3D decoder with skip connections.
        self.up3 = SpatialUp3D(c4, c3)
        self.dec3 = Factorized3DResBlock(c3 * 2, c3)

        self.up2 = SpatialUp3D(c3, c2)
        self.dec2 = Factorized3DResBlock(c2 * 2, c2)

        self.up1 = SpatialUp3D(c2, c1)
        self.dec1 = Factorized3DResBlock(c1 * 2, c1)

        # Collapse temporal dimension K -> predict 3 intermediate residual frames simultaneously.
        self.fusion_head = nn.Sequential(
            nn.Conv2d(c1 * context_frames, c1 * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(c1 * 2, c1, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(c1, 9, kernel_size=3, padding=1),
        )

    def _forward_interval_padded(self, padded_anchors: torch.Tensor) -> torch.Tensor:
        """Run single-shot 3-frame prediction on 64-padded anchors (B, K, 3, H, W)."""
        # (B, K, 3, H, W) -> (B, 3, K, H, W)
        x = padded_anchors.permute(0, 2, 1, 3, 4).contiguous()
        e0 = self.stem(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)

        d3 = self.dec3(torch.cat((self.up3(b), e2), dim=1))
        d2 = self.dec2(torch.cat((self.up2(d3), e1), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e0), dim=1))

        bsz, ch, k, hh, ww = d1.shape
        fused = d1.permute(0, 2, 1, 3, 4).reshape(bsz, k * ch, hh, ww)
        deltas = self.fusion_head(fused).reshape(bsz, 3, 3, hh, ww)
        return linear_blend_interval(padded_anchors, (0.25, 0.50, 0.75)) + deltas

    def encode_context(self, padded_anchors: torch.Tensor) -> torch.Tensor:
        """Compute and cache the single-shot 3-frame interval prediction for padded anchors."""
        self._validate_padded_anchors(padded_anchors)
        return self._forward_interval_padded(padded_anchors)

    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        """Select or piecewise-linearly sample timestep `t` from the 5-point [0, 0.25, 0.5, 0.75, 1] grid."""
        if cached_context is not None:
            expected_shape = (
                padded_anchors.shape[0],
                3,
                3,
                padded_anchors.shape[-2],
                padded_anchors.shape[-1],
            )
            if (
                not isinstance(cached_context, torch.Tensor)
                or cached_context.shape != expected_shape
                or cached_context.device != padded_anchors.device
            ):
                raise ValueError(
                    f"Invalid FLAVRNet cached_context; expected tensor {expected_shape} on {padded_anchors.device}"
                )
            pred_3 = cached_context
        else:
            pred_3 = self._forward_interval_padded(padded_anchors)
        i0, i1 = extract_central_pair(padded_anchors)
        # Stack 5 temporal nodes: [I_0, I_0.25, I_0.50, I_0.75, I_1] -> (B, 5, 3, H, W)
        nodes = torch.cat((i0.unsqueeze(1), pred_3, i1.unsqueeze(1)), dim=1)

        t_clamped = t.to(device=nodes.device, dtype=torch.float32).clamp(0.0, 1.0)
        pos = t_clamped * 4.0
        idx_lo = torch.floor(pos).long().clamp(0, 3)
        idx_hi = (idx_lo + 1).clamp(0, 4)
        frac = (pos - idx_lo.to(dtype=torch.float32)).to(dtype=nodes.dtype).view(-1, 1, 1, 1)

        batch_idx = torch.arange(nodes.shape[0], device=nodes.device)
        frame_lo = nodes[batch_idx, idx_lo]
        frame_hi = nodes[batch_idx, idx_hi]
        out = ((1.0 - frac) * frame_lo + frac * frame_hi).unsqueeze(1)
        return ModelOutput(frames=out)

    def predict_interval(
        self,
        anchors: torch.Tensor,
        timesteps: tuple[float, ...] = (0.25, 0.5, 0.75),
    ) -> ModelOutput:
        """Run native single-shot prediction for (0.25, 0.5, 0.75), falling back if custom timesteps."""
        if not timesteps:
            raise ValueError("timesteps must be non-empty")
        self._validate_anchors(anchors)
        if len(timesteps) == 3 and all(
            math.isclose(float(a), b, abs_tol=1e-6)
            for a, b in zip(timesteps, (0.25, 0.5, 0.75), strict=True)
        ):
            padded, orig_hw = pad_to_multiple(anchors, multiple=64)
            frames = unpad(self._forward_interval_padded(padded), orig_hw)
            return ModelOutput(frames=frames)
        return super().predict_interval(anchors, timesteps=timesteps)
