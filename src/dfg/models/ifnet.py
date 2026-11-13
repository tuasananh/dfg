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


class ContextEncoder(nn.Module):
    """Shared multi-scale CNN encoder producing per-frame features at [H, H/2, H/4]."""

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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f0 = self.stage0(x)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        return f0, f1, f2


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
            if prev_flow is not None:
                flow_s = F.interpolate(
                    prev_flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False
                ) / float(scale)
                mask_s = F.interpolate(
                    prev_mask_res, scale_factor=1.0 / scale, mode="bilinear", align_corners=False
                )
                x_in = torch.cat((x_in, flow_s, mask_s), dim=1)
        else:
            x_in = torch.cat((x, prev_flow, prev_mask_res), dim=1) if prev_flow is not None else x

        feat = self.down(x_in)
        for blk in self.blocks:
            feat = self.act(feat + blk(feat))
        delta = self.up_head(feat)

        if scale > 1:
            delta = F.interpolate(
                delta, scale_factor=float(scale), mode="bilinear", align_corners=False
            )
            delta_flow = delta[:, :4] * float(scale)
            delta_mask = delta[:, 4:5]
        else:
            delta_flow = delta[:, :4]
            delta_mask = delta[:, 4:5]

        flow = delta_flow if prev_flow is None else (prev_flow + delta_flow)
        mask_res = delta_mask if prev_mask_res is None else (prev_mask_res + delta_mask)
        return flow, mask_res


class RefineUNet(nn.Module):
    """Multi-scale synthesis U-Net refining warped images and context features."""

    def __init__(self, c0: int, c1: int, c2: int, extra_ctx_ch: int = 0) -> None:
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
        self.bottleneck = nn.Sequential(
            _conv_prelu(c2 * 2 + c2 * 2, c2 * 2, 3, 1),
            _conv_prelu(c2 * 2, c2 * 2, 3, 1),
        )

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
    ) -> torch.Tensor:
        e0 = self.enc0(inp0)
        e1 = self.enc1(e0)
        e2 = self.enc2(torch.cat((e1, warped_f1_0, warped_f1_1), dim=1))
        b = self.bottleneck(torch.cat((e2, warped_f2_0, warped_f2_1), dim=1))

        d2 = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat((d2, e1), dim=1))

        d1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat((d1, e0), dim=1))
        return self.out_conv(d1)


class IFNet(BaseFrameGenerator):
    """Coarse-to-fine optical flow, backward warping, occlusion mask, and U-Net refinement."""

    supports_arbitrary_t: bool = True

    def __init__(self, context_frames: int = 4, base_channels: int | None = None) -> None:
        super().__init__(context_frames=context_frames)
        c = base_channels if base_channels is not None else 42
        c0, c1, c2 = c, c * 2, c * 4

        self.context_encoder = ContextEncoder(base_c=c0)
        # Fixed-width temporal outer-frame projector for K=4 (or zero channels for K=2).
        self.outer_proj: nn.Module | None = (
            _conv_prelu(6 + c0 * 2, c0, 3, 1) if context_frames == 4 else None
        )

        # IFBlock 0 sees [I_0, I_1, t_map] (+ outer_proj if K=4).
        ctx_extra = c0 if context_frames == 4 else 0
        self.block0 = IFBlock(in_ch=6 + 1 + ctx_extra, mid_ch=128, num_res=4)
        # Blocks 1 & 2 also see [warped_I0, warped_I1, prev_flow(4), prev_mask_res(1)].
        self.block1 = IFBlock(in_ch=6 + 6 + 1 + 4 + 1 + ctx_extra, mid_ch=128, num_res=4)
        self.block2 = IFBlock(in_ch=6 + 6 + 1 + 4 + 1 + ctx_extra, mid_ch=96, num_res=3)

        self.refine_unet = RefineUNet(c0=c0, c1=c1, c2=c2, extra_ctx_ch=ctx_extra)

    def encode_context(
        self, padded_anchors: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], torch.Tensor | None]:
        """Extract multi-scale ContextEncoder pyramids across all K anchor frames once."""
        b, k, c, h, w = padded_anchors.shape
        flat = padded_anchors.reshape(b * k, c, h, w)
        f0, f1, f2 = self.context_encoder(flat)
        f0_k = [t for t in f0.reshape(b, k, -1, h, w).unbind(dim=1)]
        f1_k = [t for t in f1.reshape(b, k, -1, h // 2, w // 2).unbind(dim=1)]
        f2_k = [t for t in f2.reshape(b, k, -1, h // 4, w // 4).unbind(dim=1)]

        outer_feat: torch.Tensor | None = None
        if self.outer_proj is not None:
            outer_rgb = torch.cat((padded_anchors[:, 0], padded_anchors[:, 3]), dim=1)
            outer_f0 = torch.cat((f0_k[0], f0_k[3]), dim=1)
            outer_feat = self.outer_proj(torch.cat((outer_rgb, outer_f0), dim=1))
        return f0_k, f1_k, f2_k, outer_feat

    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        f0_k, f1_k, f2_k, outer_feat = (
            cached_context if cached_context is not None else self.encode_context(padded_anchors)
        )
        i0, i1 = extract_central_pair(padded_anchors)
        idx0, idx1 = (0, 1) if self.context_frames == 2 else (1, 2)
        feat0_0, feat0_1 = f0_k[idx0], f0_k[idx1]
        feat1_0, feat1_1 = f1_k[idx0], f1_k[idx1]
        feat2_0, feat2_1 = f2_k[idx0], f2_k[idx1]

        b, _, h, w = i0.shape
        t_map = t.to(device=i0.device, dtype=i0.dtype).view(b, 1, 1, 1).expand(b, 1, h, w)
        base_inputs = (i0, i1, t_map) if outer_feat is None else (i0, i1, t_map, outer_feat)
        base_cat = torch.cat(base_inputs, dim=1)

        # Stage 0: scale 4 (H/4)
        flow, mask_res = self.block0(base_cat, None, None, scale=4)
        w_i0 = backward_warp(i0, flow[:, :2])
        w_i1 = backward_warp(i1, flow[:, 2:4])

        # Stage 1: scale 2 (H/2)
        flow, mask_res = self.block1(
            torch.cat((base_cat, w_i0, w_i1), dim=1), flow, mask_res, scale=2
        )
        w_i0 = backward_warp(i0, flow[:, :2])
        w_i1 = backward_warp(i1, flow[:, 2:4])

        # Stage 2: scale 1 (H)
        flow, mask_res = self.block2(
            torch.cat((base_cat, w_i0, w_i1), dim=1), flow, mask_res, scale=1
        )
        w_i0 = backward_warp(i0, flow[:, :2])
        w_i1 = backward_warp(i1, flow[:, 2:4])

        # Anchor-consistent occlusion mask: when mask_res==0, mask == (1 - t).
        t_clamped = t.to(device=i0.device, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
        base_logit = torch.logit(1.0 - t_clamped).view(b, 1, 1, 1)
        mask = torch.sigmoid(base_logit + mask_res.float()).to(dtype=i0.dtype)
        warped_blend = mask * w_i0 + (1.0 - mask) * w_i1

        # Warp multi-scale features using scaled flows.
        flow_half = (
            F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        )
        flow_qtr = (
            F.interpolate(flow, scale_factor=0.25, mode="bilinear", align_corners=False) * 0.25
        )

        wf0_0 = backward_warp(feat0_0, flow[:, :2])
        wf0_1 = backward_warp(feat0_1, flow[:, 2:4])
        wf1_0 = backward_warp(feat1_0, flow_half[:, :2])
        wf1_1 = backward_warp(feat1_1, flow_half[:, 2:4])
        wf2_0 = backward_warp(feat2_0, flow_qtr[:, :2])
        wf2_1 = backward_warp(feat2_1, flow_qtr[:, 2:4])

        refine_inputs = [w_i0, w_i1, warped_blend, flow, mask, wf0_0, wf0_1]
        if outer_feat is not None:
            refine_inputs.append(outer_feat)
        delta_rgb = self.refine_unet(
            torch.cat(refine_inputs, dim=1),
            wf1_0,
            wf1_1,
            wf2_0,
            wf2_1,
        )
        out_frame = warped_blend + delta_rgb
        return ModelOutput(
            frames=out_frame.unsqueeze(1),
            flows=flow.unsqueeze(1),
            masks=mask.unsqueeze(1),
        )
