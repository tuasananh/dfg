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


def _extrapolate_outer_flows(flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extrapolate constant-velocity flows F_{t->-1} and F_{t->2} without t=0/1 singularities."""
    f_t0, f_t1 = flow[:, :2], flow[:, 2:4]
    return 2.0 * f_t0 - f_t1, 2.0 * f_t1 - f_t0


class ContextEncoder(nn.Module):
    """Shared multi-scale CNN encoder producing per-frame features at [H, H/2, H/4, H/8]."""

    def __init__(self, feat_dims: tuple[int, int, int, int]) -> None:
        super().__init__()
        c0, c1, c2, c3 = feat_dims
        self.stage0 = nn.Sequential(_conv_prelu(3, c0, 3, 1), _conv_prelu(c0, c0, 3, 1))
        self.stage1 = nn.Sequential(
            _conv_prelu(c0, c1, 3, 2),
            _conv_prelu(c1, c1, 3, 1),
            _conv_prelu(c1, c1, 3, 1),
        )
        self.stage2 = nn.Sequential(
            _conv_prelu(c1, c2, 3, 2),
            _conv_prelu(c2, c2, 3, 1),
            _conv_prelu(c2, c2, 3, 1),
        )
        self.stage3 = nn.Sequential(
            _conv_prelu(c2, c3, 3, 2),
            _conv_prelu(c3, c3, 3, 1),
            _conv_prelu(c3, c3, 3, 1),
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
    """Native-scale feature-aware optical flow and occlusion mask refinement block."""

    def __init__(
        self,
        in_ch: int,
        mid_ch: int,
        dilations: tuple[int, ...],
        down_factor: int = 1,
    ) -> None:
        super().__init__()
        self.down_factor = down_factor
        self.stem = nn.Sequential(
            _conv_prelu(in_ch, mid_ch, 3, down_factor),
            _conv_prelu(mid_ch, mid_ch, 3, 1),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(mid_ch, mid_ch, 3, 1, padding=d, dilation=d),
                    nn.PReLU(mid_ch),
                    nn.Conv2d(mid_ch, mid_ch, 3, 1, padding=d, dilation=d),
                )
                for d in dilations
            ]
        )
        self.act = nn.PReLU(mid_ch)
        self.up_head = nn.Sequential(
            _conv_prelu(mid_ch, mid_ch // 2, 3, 1),
            nn.Conv2d(mid_ch // 2, 5, kernel_size=3, padding=1),
        )
        out_conv = self.up_head[-1]
        assert isinstance(out_conv, nn.Conv2d)
        nn.init.normal_(out_conv.weight, std=1e-3)
        if out_conv.bias is not None:
            nn.init.zeros_(out_conv.bias)

    def forward(
        self,
        x_in: torch.Tensor,
        prev_flow: torch.Tensor | None,
        prev_mask_res: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.stem(x_in)
        del x_in
        for blk in self.blocks:
            feat = self.act(feat + blk(feat))
        if self.down_factor > 1:
            feat = F.interpolate(
                feat, scale_factor=float(self.down_factor), mode="bilinear", align_corners=False
            )
        # Accumulate coarse-to-fine flow and mask residuals in float32 across scales.
        delta = self.up_head(feat).float()
        del feat
        delta_flow, delta_mask = delta[:, :4], delta[:, 4:5]
        flow = delta_flow if prev_flow is None else (prev_flow.float() + delta_flow)
        mask_res = delta_mask if prev_mask_res is None else (prev_mask_res.float() + delta_mask)
        return flow, mask_res


class RefineUNet(nn.Module):
    """4-scale synthesis U-Net (H..H/8) with static/occlusion gating."""

    def __init__(
        self,
        feat_dims: tuple[int, int, int, int],
        unet_dims: tuple[int, int, int, int],
        outer_dims: tuple[int, int, int, int],
    ) -> None:
        super().__init__()
        c0, c1, c2, c3 = feat_dims
        u0, u1, u2, u3 = unet_dims
        o0, o1, o2, o3 = outer_dims

        in0 = 19 + c0 * 2 + o0
        self.enc0 = nn.Sequential(_conv_prelu(in0, u0, 3, 1), _conv_prelu(u0, u0, 3, 1))
        self.enc1 = nn.Sequential(_conv_prelu(u0, u1, 3, 2), _conv_prelu(u1, u1, 3, 1))
        self.enc2 = nn.Sequential(
            _conv_prelu(u1 + c1 * 2 + o1, u2, 3, 2),
            _conv_prelu(u2, u2, 3, 1),
        )
        self.enc3 = nn.Sequential(
            _conv_prelu(u2 + c2 * 2 + o2, u3, 3, 2),
            _conv_prelu(u3, u3, 3, 1),
        )
        self.bottleneck = nn.Sequential(
            _conv_prelu(u3 + c3 * 2 + o3, u3, 3, 1),
            _conv_prelu(u3, u3, 3, 1),
        )

        self.dec3 = _conv_prelu(u3 + u2, u2, 3, 1)
        self.dec2 = _conv_prelu(u2 + u1, u1, 3, 1)
        self.dec1 = _conv_prelu(u1 + u0, u0, 3, 1)
        self.out_conv = nn.Sequential(
            _conv_prelu(u0, u0, 3, 1),
            nn.Conv2d(u0, 5, kernel_size=3, padding=1),
        )
        out_head = self.out_conv[-1]
        assert isinstance(out_head, nn.Conv2d)
        nn.init.normal_(out_head.weight, std=1e-3)
        if out_head.bias is not None:
            nn.init.zeros_(out_head.bias)

    def forward(
        self,
        inp0: torch.Tensor,
        s1_cat: torch.Tensor,
        s2_cat: torch.Tensor,
        s3_cat: torch.Tensor,
    ) -> torch.Tensor:
        e0 = self.enc0(inp0)
        del inp0
        e1 = self.enc1(e0)
        e2 = self.enc2(torch.cat((e1, s1_cat), dim=1))
        del s1_cat
        e3 = self.enc3(torch.cat((e2, s2_cat), dim=1))
        del s2_cat
        b = self.bottleneck(torch.cat((e3, s3_cat), dim=1))
        del s3_cat

        d3 = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        del b, e3
        d3 = self.dec3(torch.cat((d3, e2), dim=1))
        del e2

        d2 = F.interpolate(d3, scale_factor=2.0, mode="bilinear", align_corners=False)
        del d3
        d2 = self.dec2(torch.cat((d2, e1), dim=1))
        del e1

        d1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        del d2
        d1 = self.dec1(torch.cat((d1, e0), dim=1))
        del e0
        out = self.out_conv(d1)
        del d1
        return out


class IFNet(BaseFrameGenerator):
    """4-scale coarse-to-fine optical flow, backward warping, occlusion mask, and U-Net refinement."""

    supports_arbitrary_t: bool = True
    supports_flow: bool = True
    _SCALES: tuple[int, ...] = (8, 4, 2, 1)

    def __init__(self, context_frames: int = 4, base_channels: int | None = None) -> None:
        super().__init__(context_frames=context_frames, base_channels=base_channels)
        c = base_channels if base_channels is not None else 32
        self._base_c = c
        feat_dims = (c, c * 2, c * 4, c * 5)
        c0, c1, c2, c3 = feat_dims
        u0 = max(8, ((c * 9 // 8) // 4) * 4)
        unet_dims = (u0, u0 * 2, u0 * 4, u0 * 6)

        self._feat_dims = feat_dims
        self.context_encoder = ContextEncoder(feat_dims=feat_dims)

        if context_frames == 4:
            outer_dims = (c0 // 2, c1 // 2, c2 // 2, c3 // 2)
            o0, o1, o2, o3 = outer_dims
            self.outer_proj3: nn.Module | None = _conv_prelu(c3 * 2, o3, 1, 1)
            self.outer_proj2: nn.Module | None = _conv_prelu(6 + c2 * 2, o2, 1, 1)
            self.outer_proj1: nn.Module | None = _conv_prelu(6 + c1 * 2, o1, 1, 1)
            self.outer_proj0: nn.Module | None = _conv_prelu(6 + c0 * 2, o0, 1, 1)
            self.outer_proj_u3: nn.Module | None = _conv_prelu(c3 * 2, o3, 1, 1)
        else:
            outer_dims = (0, 0, 0, 0)
            o0 = o1 = o2 = o3 = 0
            self.outer_proj3 = None
            self.outer_proj2 = None
            self.outer_proj1 = None
            self.outer_proj0 = None
            self.outer_proj_u3 = None
        self._outer_dims = outer_dims

        mid_s8 = max(16, ((c * 9 // 2) // 8) * 8)
        mid_s4 = max(16, c * 4)
        mid_s2 = max(16, ((c * 9 // 4) // 8) * 8)
        mid_s1 = max(16, c * 2)

        self.blocks = nn.ModuleList(
            [
                IFBlock(
                    in_ch=6 + c3 * 2 + 1 + o3,
                    mid_ch=mid_s8,
                    dilations=(1, 2, 2, 1),
                    down_factor=1,
                ),
                IFBlock(
                    in_ch=12 + c2 * 2 + 6 + o2,
                    mid_ch=mid_s4,
                    dilations=(1, 2, 2, 1),
                    down_factor=1,
                ),
                IFBlock(
                    in_ch=12 + c1 * 2 + 6 + o1,
                    mid_ch=mid_s2,
                    dilations=(1, 2, 1),
                    down_factor=1,
                ),
                IFBlock(
                    in_ch=12 + c0 * 2 + 6 + o0,
                    mid_ch=mid_s1,
                    dilations=(1, 1),
                    down_factor=2,
                ),
            ]
        )

        self.refine_unet = RefineUNet(
            feat_dims=feat_dims,
            unet_dims=unet_dims,
            outer_dims=outer_dims,
        )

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

        outer_s3: torch.Tensor | None = None
        if self.outer_proj3 is not None:
            outer_s3 = self.outer_proj3(torch.cat((f3_k[:, 0], f3_k[:, 3]), dim=1))
        return f0_k, f1_k, f2_k, f3_k, outer_s3

    def _validate_cached_context(
        self, cached_context: Any, padded_anchors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not isinstance(cached_context, tuple) or len(cached_context) != 5:
            raise ValueError("Invalid IFNet cached_context: expected 5-tuple")
        f0_k, f1_k, f2_k, f3_k, outer_s3 = cached_context
        b, k, _, h, w = padded_anchors.shape
        c0, c1, c2, c3 = self._feat_dims
        expected_shapes = (
            (f0_k, (b, k, c0, h, w)),
            (f1_k, (b, k, c1, h // 2, w // 2)),
            (f2_k, (b, k, c2, h // 4, w // 4)),
            (f3_k, (b, k, c3, h // 8, w // 8)),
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
            o3 = self._outer_dims[3]
            if (
                not isinstance(outer_s3, torch.Tensor)
                or outer_s3.shape != (b, o3, h // 8, w // 8)
                or outer_s3.device != padded_anchors.device
            ):
                raise ValueError("Invalid IFNet cached_context outer_s3 for K=4")
        elif outer_s3 is not None:
            raise ValueError("Invalid IFNet cached_context: outer_s3 must be None for K=2")
        return f0_k, f1_k, f2_k, f3_k, outer_s3

    def _warp_outer_with_rgb(
        self,
        im1: torch.Tensor,
        fm1_feat: torch.Tensor,
        i2: torch.Tensor,
        f2_feat: torch.Tensor,
        flow: torch.Tensor,
        proj: nn.Module,
    ) -> torch.Tensor:
        fm1, fp2 = _extrapolate_outer_flows(flow)
        wm1 = backward_warp(torch.cat((im1, fm1_feat), dim=1), fm1)
        wp2 = backward_warp(torch.cat((i2, f2_feat), dim=1), fp2)
        out = proj(torch.cat((wm1, wp2), dim=1))
        del wm1, wp2, fm1, fp2
        return out

    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        f0_k, f1_k, f2_k, f3_k, outer_s3 = (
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
        dtype = i0.dtype
        device = i0.device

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
        else:
            im1 = i2 = im1_s2 = i2_s2 = im1_s4 = i2_s4 = None

        t_col = t.to(device=device, dtype=dtype).view(b, 1, 1, 1)

        # Scale 8 (H/8): initial flow & mask residual.
        s8_parts = [i0_s8, i1_s8, feat3_0, feat3_1, t_col.expand(b, 1, h // 8, w // 8)]
        if outer_s3 is not None:
            s8_parts.append(outer_s3)
        flow, mask_res = self.blocks[0](torch.cat(s8_parts, dim=1), None, None)
        del s8_parts, i0_s8, i1_s8

        # Scale 4, 2, 1 native-resolution feature-aware refinement.
        scale_specs = (
            (self.blocks[1], i0_s4, i1_s4, feat2_0, feat2_1, im1_s4, i2_s4, f2_k, self.outer_proj2),
            (self.blocks[2], i0_s2, i1_s2, feat1_0, feat1_1, im1_s2, i2_s2, f1_k, self.outer_proj1),
            (self.blocks[3], i0, i1, feat0_0, feat0_1, im1, i2, f0_k, self.outer_proj0),
        )
        for blk, ci0, ci1, cf0, cf1, cm1, cp2, cf_k, o_proj in scale_specs:
            flow = F.interpolate(flow, scale_factor=2.0, mode="bilinear", align_corners=False) * 2.0
            mask_res = F.interpolate(
                mask_res, scale_factor=2.0, mode="bilinear", align_corners=False
            )
            w0 = backward_warp(torch.cat((ci0, cf0), dim=1), flow[:, :2])
            w1 = backward_warp(torch.cat((ci1, cf1), dim=1), flow[:, 2:4])
            parts = [
                ci0,
                ci1,
                w0,
                w1,
                t_col.expand(b, 1, ci0.shape[-2], ci0.shape[-1]),
                flow.to(dtype=dtype),
                mask_res.to(dtype=dtype),
            ]
            if o_proj is not None and cm1 is not None and cp2 is not None:
                parts.append(
                    self._warp_outer_with_rgb(cm1, cf_k[:, 0], cp2, cf_k[:, 3], flow, o_proj)
                )
            stage_in = torch.cat(parts, dim=1)
            del parts, w0, w1
            flow, mask_res = blk(stage_in, flow, mask_res)
            del stage_in
        del i0_s2, i1_s2, i0_s4, i1_s4

        # Anchor-consistent occlusion mask initialization: when mask_res == 0, mask == (1 - t).
        t_clamped = t.to(device=device, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
        base_logit = torch.logit(1.0 - t_clamped).view(b, 1, 1, 1)
        mask_init = torch.sigmoid(base_logit + mask_res).to(dtype=dtype)

        # Full-res warping for RefineUNet.
        w0_full = backward_warp(torch.cat((i0, feat0_0), dim=1), flow[:, :2])
        w_i0, wf0_0 = w0_full[:, :3], w0_full[:, 3:]
        del w0_full

        w1_full = backward_warp(torch.cat((i1, feat0_1), dim=1), flow[:, 2:4])
        w_i1, wf0_1 = w1_full[:, :3], w1_full[:, 3:]
        del w1_full

        warped_blend_init = mask_init * w_i0 + (1.0 - mask_init) * w_i1
        diff_rgb = (w_i0 - w_i1).abs()

        flow_f32 = flow.float()
        mag_t0 = torch.sqrt(flow_f32[:, 0:2].square().sum(dim=1, keepdim=True) + 1e-6)
        mag_t1 = torch.sqrt(flow_f32[:, 2:4].square().sum(dim=1, keepdim=True) + 1e-6)
        flow_mag = torch.cat((mag_t0, mag_t1), dim=1).to(dtype=dtype)
        del flow_f32, mag_t0, mag_t1

        flow_cast = flow.to(dtype=dtype)
        inp0_parts = [
            w_i0,
            w_i1,
            diff_rgb,
            warped_blend_init,
            flow_cast,
            flow_mag,
            mask_init,
            wf0_0,
            wf0_1,
        ]
        del diff_rgb, flow_mag, mask_init, warped_blend_init, wf0_0, wf0_1
        if self.outer_proj0 is not None and im1 is not None and i2 is not None:
            inp0_parts.append(
                self._warp_outer_with_rgb(im1, f0_k[:, 0], i2, f0_k[:, 3], flow, self.outer_proj0)
            )
        inp0 = torch.cat(inp0_parts, dim=1)
        del inp0_parts

        # Multi-scale warped features for RefineUNet H/2, H/4, H/8.
        flow_half = _downsample_flow(flow, 2)
        wf1_0, wf1_1 = _warp_pair(feat1_0, feat1_1, flow_half)
        s1_parts = [wf1_0, wf1_1]
        if self.outer_proj1 is not None and im1_s2 is not None and i2_s2 is not None:
            s1_parts.append(
                self._warp_outer_with_rgb(
                    im1_s2, f1_k[:, 0], i2_s2, f1_k[:, 3], flow_half, self.outer_proj1
                )
            )
        s1_cat = torch.cat(s1_parts, dim=1)
        del s1_parts, wf1_0, wf1_1, flow_half, im1_s2, i2_s2

        flow_qtr = _downsample_flow(flow, 4)
        wf2_0, wf2_1 = _warp_pair(feat2_0, feat2_1, flow_qtr)
        s2_parts = [wf2_0, wf2_1]
        if self.outer_proj2 is not None and im1_s4 is not None and i2_s4 is not None:
            s2_parts.append(
                self._warp_outer_with_rgb(
                    im1_s4, f2_k[:, 0], i2_s4, f2_k[:, 3], flow_qtr, self.outer_proj2
                )
            )
        s2_cat = torch.cat(s2_parts, dim=1)
        del s2_parts, wf2_0, wf2_1, flow_qtr, im1_s4, i2_s4

        flow_eighth = _downsample_flow(flow, 8)
        del flow
        wf3_0, wf3_1 = _warp_pair(feat3_0, feat3_1, flow_eighth)
        s3_parts = [wf3_0, wf3_1]
        if self.outer_proj_u3 is not None:
            fm1_8, fp2_8 = _extrapolate_outer_flows(flow_eighth)
            wm1_3 = backward_warp(f3_k[:, 0], fm1_8)
            wp2_3 = backward_warp(f3_k[:, 3], fp2_8)
            s3_parts.append(self.outer_proj_u3(torch.cat((wm1_3, wp2_3), dim=1)))
            del fm1_8, fp2_8, wm1_3, wp2_3
        s3_cat = torch.cat(s3_parts, dim=1)
        del s3_parts, wf3_0, wf3_1, flow_eighth

        refine_out = self.refine_unet(inp0, s1_cat, s2_cat, s3_cat)
        del inp0, s1_cat, s2_cat, s3_cat

        delta_rgb = refine_out[:, :3]
        delta_mask = refine_out[:, 3:4].float()
        res_gate_logit = refine_out[:, 4:5]
        del refine_out

        mask_final = torch.sigmoid(base_logit + mask_res + delta_mask).to(dtype=dtype)
        del mask_res, delta_mask
        warped_blend = mask_final * w_i0 + (1.0 - mask_final) * w_i1
        del w_i0, w_i1
        out_frame = warped_blend + torch.sigmoid(res_gate_logit) * delta_rgb
        del warped_blend, res_gate_logit, delta_rgb

        return ModelOutput(
            frames=out_frame.unsqueeze(1),
            flows=flow_cast.unsqueeze(1),
            masks=mask_final.unsqueeze(1),
        )
