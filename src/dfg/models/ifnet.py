"""RIFE / IFNet-style Coarse-to-Fine Optical Flow + Backward Warping + Refinement UNet."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dfg.models.base import (
    BaseFrameGenerator,
    ModelOutput,
    backward_warp,
    extract_central_pair,
)


def _conv_prelu(in_ch: int, out_ch: int, k: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=k // 2),
        nn.PReLU(out_ch),
    )


def _downsample_flow(flow: torch.Tensor, scale: float) -> torch.Tensor:
    """Downsample flow by integer `scale` while dividing pixel displacements by `scale`."""
    factor = 1.0 / float(scale)
    return F.interpolate(flow, scale_factor=factor, mode="bilinear", align_corners=False) * factor


def _warp_pair(
    src0: torch.Tensor, src1: torch.Tensor, flow: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-warp endpoint pair using packed 4-channel flow [F_{t->0}, F_{t->1}]."""
    return backward_warp(src0, flow[:, :2]), backward_warp(src1, flow[:, 2:4])


class ContextEncoder(nn.Module):
    """Shared multi-scale CNN encoder producing per-frame features at [H, H/2, H/4, H/8]."""

    def __init__(self, base_c: int = 32) -> None:
        super().__init__()
        self.stage0 = nn.Sequential(_conv_prelu(3, base_c, 3, 1), _conv_prelu(base_c, base_c, 3, 1))
        self.stage1 = nn.Sequential(
            _conv_prelu(base_c, base_c * 2, 3, 2),
            _conv_prelu(base_c * 2, base_c * 2, 3, 1),
        )
        self.stage2 = nn.Sequential(
            _conv_prelu(base_c * 2, base_c * 4, 3, 2),
            _conv_prelu(base_c * 4, base_c * 4, 3, 1),
        )
        self.stage3 = nn.Sequential(
            _conv_prelu(base_c * 4, base_c * 4, 3, 2),
            _conv_prelu(base_c * 4, base_c * 4, 3, 1),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f0 = self.stage0(x)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return f0, f1, f2, f3


class IFBlock(nn.Module):
    """Coarse-to-fine intermediate flow and occlusion mask refinement block."""

    def __init__(self, in_ch: int, mid_ch: int = 128, num_res: int = 4) -> None:
        super().__init__()
        self.down = nn.Sequential(
            _conv_prelu(in_ch, mid_ch // 2, 3, 2),
            _conv_prelu(mid_ch // 2, mid_ch, 3, 2),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    _conv_prelu(mid_ch, mid_ch, 3, 1),
                    nn.Conv2d(mid_ch, mid_ch, 3, 1, 1),
                )
                for _ in range(num_res)
            ]
        )
        self.act = nn.PReLU(mid_ch)
        self.up_head = nn.ConvTranspose2d(mid_ch, 5, kernel_size=4, stride=4, padding=0)
        nn.init.normal_(self.up_head.weight, std=1e-3)
        nn.init.zeros_(self.up_head.bias)

    def forward(
        self,
        x: torch.Tensor,
        prev_flow: torch.Tensor | None,
        prev_mask_res: torch.Tensor | None,
        scale: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if scale > 1:
            x_in = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if prev_flow is not None and prev_mask_res is not None:
                flow_s = _downsample_flow(prev_flow, scale).to(dtype=x_in.dtype)
                mask_s = F.interpolate(
                    prev_mask_res.to(dtype=x_in.dtype),
                    scale_factor=1.0 / scale,
                    mode="bilinear",
                    align_corners=False,
                )
                x_in = torch.cat((x_in, flow_s, mask_s), dim=1)
        elif prev_flow is not None and prev_mask_res is not None:
            x_in = torch.cat(
                (x, prev_flow.to(dtype=x.dtype), prev_mask_res.to(dtype=x.dtype)), dim=1
            )
        else:
            x_in = x

        feat = self.down(x_in)
        for blk in self.blocks:
            feat = self.act(feat + blk(feat))
        # Accumulate coarse-to-fine flow and mask residuals in float32 across scales.
        delta = self.up_head(feat).float()

        if scale > 1:
            delta = F.interpolate(
                delta, scale_factor=float(scale), mode="bilinear", align_corners=False
            )
            delta_flow = delta[:, :4] * float(scale)
            delta_mask = delta[:, 4:5]
        else:
            delta_flow = delta[:, :4]
            delta_mask = delta[:, 4:5]

        flow = delta_flow if prev_flow is None else (prev_flow.float() + delta_flow)
        mask_res = delta_mask if prev_mask_res is None else (prev_mask_res.float() + delta_mask)
        return flow, mask_res


class RefineUNet(nn.Module):
    """4-scale synthesis U-Net (H..H/8) refining warped images and context features."""

    def __init__(self, c0: int, c1: int, c2: int, c3: int, extra_ctx_ch: int = 0) -> None:
        super().__init__()
        in0 = 3 * 3 + 4 + 1 + c0 * 2 + extra_ctx_ch
        self.enc0 = nn.Sequential(_conv_prelu(in0, c0 * 2, 3, 1), _conv_prelu(c0 * 2, c0 * 2, 3, 1))
        self.enc1 = nn.Sequential(
            _conv_prelu(c0 * 2, c1 * 2, 3, 2),
            _conv_prelu(c1 * 2, c1 * 2, 3, 1),
        )
        self.enc2 = nn.Sequential(
            _conv_prelu(c1 * 2 + c1 * 2, c2 * 2, 3, 2),
            _conv_prelu(c2 * 2, c2 * 2, 3, 1),
        )
        self.enc3 = nn.Sequential(
            _conv_prelu(c2 * 2 + c2 * 2, c3 * 2, 3, 2),
            _conv_prelu(c3 * 2, c3 * 2, 3, 1),
        )
        self.bottleneck = nn.Sequential(
            _conv_prelu(c3 * 2 + c3 * 2, c3 * 2, 3, 1),
            _conv_prelu(c3 * 2, c3 * 2, 3, 1),
        )

        self.dec3 = _conv_prelu(c3 * 2 + c2 * 2, c2 * 2, 3, 1)
        self.dec2 = _conv_prelu(c2 * 2 + c1 * 2, c1 * 2, 3, 1)
        self.dec1 = _conv_prelu(c1 * 2 + c0 * 2, c0 * 2, 3, 1)
        self.out_conv = nn.Sequential(
            _conv_prelu(c0 * 2, c0, 3, 1),
            nn.Conv2d(c0, 3, kernel_size=3, padding=1),
        )

    def forward(
        self,
        inp0: torch.Tensor,
        warped_f1_0: torch.Tensor,
        warped_f1_1: torch.Tensor,
        warped_f2_0: torch.Tensor,
        warped_f2_1: torch.Tensor,
        warped_f3_0: torch.Tensor,
        warped_f3_1: torch.Tensor,
    ) -> torch.Tensor:
        e0 = self.enc0(inp0)
        e1 = self.enc1(e0)
        e2 = self.enc2(torch.cat((e1, warped_f1_0, warped_f1_1), dim=1))
        e3 = self.enc3(torch.cat((e2, warped_f2_0, warped_f2_1), dim=1))
        b = self.bottleneck(torch.cat((e3, warped_f3_0, warped_f3_1), dim=1))

        d3 = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat((d3, e2), dim=1))

        d2 = F.interpolate(d3, scale_factor=2.0, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat((d2, e1), dim=1))

        d1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat((d1, e0), dim=1))
        return self.out_conv(d1)


class IFNet(BaseFrameGenerator):
    """4-scale coarse-to-fine optical flow, backward warping, occlusion mask, and U-Net refinement."""

    supports_arbitrary_t: bool = True
    supports_flow: bool = True
    _SCALES: tuple[int, ...] = (8, 4, 2, 1)

    def __init__(self, context_frames: int = 4, base_channels: int | None = None) -> None:
        super().__init__(context_frames=context_frames, base_channels=base_channels)
        c = base_channels if base_channels is not None else 30
        self._base_c = c
        c0, c1, c2, c3 = c, c * 2, c * 4, c * 4

        self.context_encoder = ContextEncoder(base_c=c0)
        # Fixed-width temporal outer-frame projector for K=4 (or zero channels for K=2).
        self.outer_proj: nn.Module | None = (
            _conv_prelu(6 + c0 * 2, c0, 3, 1) if context_frames == 4 else None
        )

        # Stage 0 (scale=8) sees [I_0, I_1, t_map] (+ outer_proj if K=4).
        # Finer stages (scales 4, 2, 1) also see [warped_I0, warped_I1, prev_flow(4), prev_mask_res(1)].
        ctx_extra = c0 if context_frames == 4 else 0
        self.blocks = nn.ModuleList(
            [
                IFBlock(in_ch=6 + 1 + ctx_extra, mid_ch=120, num_res=4),
                IFBlock(in_ch=6 + 6 + 1 + 4 + 1 + ctx_extra, mid_ch=112, num_res=4),
                IFBlock(in_ch=6 + 6 + 1 + 4 + 1 + ctx_extra, mid_ch=96, num_res=3),
                IFBlock(in_ch=6 + 6 + 1 + 4 + 1 + ctx_extra, mid_ch=64, num_res=2),
            ]
        )

        self.refine_unet = RefineUNet(c0=c0, c1=c1, c2=c2, c3=c3, extra_ctx_ch=ctx_extra)

    def encode_context(
        self, padded_anchors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Extract multi-scale ContextEncoder pyramids across all K anchor frames once."""
        self._validate_padded_anchors(padded_anchors)
        b, k, c, h, w = padded_anchors.shape
        flat = padded_anchors.reshape(b * k, c, h, w)
        f0, f1, f2, f3 = self.context_encoder(flat)
        f0_k = f0.reshape(b, k, -1, h, w)
        f1_k = f1.reshape(b, k, -1, h // 2, w // 2)
        f2_k = f2.reshape(b, k, -1, h // 4, w // 4)
        f3_k = f3.reshape(b, k, -1, h // 8, w // 8)

        outer_feat: torch.Tensor | None = None
        if self.outer_proj is not None:
            outer_rgb = torch.cat((padded_anchors[:, 0], padded_anchors[:, 3]), dim=1)
            outer_f0 = torch.cat((f0_k[:, 0], f0_k[:, 3]), dim=1)
            outer_feat = self.outer_proj(torch.cat((outer_rgb, outer_f0), dim=1))
        return f0_k, f1_k, f2_k, f3_k, outer_feat

    def _validate_cached_context(
        self, cached_context: Any, padded_anchors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not isinstance(cached_context, tuple) or len(cached_context) != 5:
            raise ValueError("Invalid IFNet cached_context: expected 5-tuple")
        f0_k, f1_k, f2_k, f3_k, outer_feat = cached_context
        b, k, _, h, w = padded_anchors.shape
        c0 = self._base_c
        expected_shapes = (
            (f0_k, (b, k, c0, h, w)),
            (f1_k, (b, k, c0 * 2, h // 2, w // 2)),
            (f2_k, (b, k, c0 * 4, h // 4, w // 4)),
            (f3_k, (b, k, c0 * 4, h // 8, w // 8)),
        )
        for tensor, exp in expected_shapes:
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != exp
                or tensor.device != padded_anchors.device
            ):
                raise ValueError(
                    f"Invalid IFNet cached_context tensor; expected {exp} on {padded_anchors.device}"
                )
        if k == 4:
            if (
                not isinstance(outer_feat, torch.Tensor)
                or outer_feat.shape != (b, c0, h, w)
                or outer_feat.device != padded_anchors.device
            ):
                raise ValueError("Invalid IFNet cached_context outer_feat for K=4")
        elif outer_feat is not None:
            raise ValueError("Invalid IFNet cached_context: outer_feat must be None for K=2")
        return f0_k, f1_k, f2_k, f3_k, outer_feat

    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        f0_k, f1_k, f2_k, f3_k, outer_feat = (
            self._validate_cached_context(cached_context, padded_anchors)
            if cached_context is not None
            else self.encode_context(padded_anchors)
        )
        i0, i1 = extract_central_pair(padded_anchors)
        feat0_0, feat0_1 = extract_central_pair(f0_k)
        feat1_0, feat1_1 = extract_central_pair(f1_k)
        feat2_0, feat2_1 = extract_central_pair(f2_k)
        feat3_0, feat3_1 = extract_central_pair(f3_k)

        b, _, h, w = i0.shape
        t_map = t.to(device=i0.device, dtype=i0.dtype).view(b, 1, 1, 1).expand(b, 1, h, w)
        base_inputs = (i0, i1, t_map) if outer_feat is None else (i0, i1, t_map, outer_feat)
        base_cat = torch.cat(base_inputs, dim=1)

        flow: torch.Tensor | None = None
        mask_res: torch.Tensor | None = None
        w_i0, w_i1 = i0, i1
        for block, scale in zip(self.blocks, self._SCALES, strict=True):
            stage_in = base_cat if flow is None else torch.cat((base_cat, w_i0, w_i1), dim=1)
            flow, mask_res = block(stage_in, flow, mask_res, scale=scale)
            w_i0, w_i1 = _warp_pair(i0, i1, flow)

        assert flow is not None and mask_res is not None

        # Anchor-consistent occlusion mask: when mask_res==0, mask == (1 - t).
        t_clamped = t.to(device=i0.device, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
        base_logit = torch.logit(1.0 - t_clamped).view(b, 1, 1, 1)
        mask = torch.sigmoid(base_logit + mask_res).to(dtype=i0.dtype)
        warped_blend = mask * w_i0 + (1.0 - mask) * w_i1

        # Warp multi-scale features using scaled flows.
        flow_half = _downsample_flow(flow, 2)
        flow_qtr = _downsample_flow(flow, 4)
        flow_eighth = _downsample_flow(flow, 8)

        wf0_0, wf0_1 = _warp_pair(feat0_0, feat0_1, flow)
        wf1_0, wf1_1 = _warp_pair(feat1_0, feat1_1, flow_half)
        wf2_0, wf2_1 = _warp_pair(feat2_0, feat2_1, flow_qtr)
        wf3_0, wf3_1 = _warp_pair(feat3_0, feat3_1, flow_eighth)

        flow_cast = flow.to(dtype=i0.dtype)
        refine_inputs = [w_i0, w_i1, warped_blend, flow_cast, mask, wf0_0, wf0_1]
        if outer_feat is not None:
            refine_inputs.append(outer_feat)
        delta_rgb = self.refine_unet(
            torch.cat(refine_inputs, dim=1),
            wf1_0,
            wf1_1,
            wf2_0,
            wf2_1,
            wf3_0,
            wf3_1,
        )
        out_frame = warped_blend + delta_rgb
        return ModelOutput(
            frames=out_frame.unsqueeze(1),
            flows=flow_cast.unsqueeze(1),
            masks=mask.unsqueeze(1),
        )
