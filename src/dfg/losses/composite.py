"""Unified composite loss: Charbonnier L1 + Multi-Scale Laplacian Pyramid + frozen LPIPS."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dfg.config import LossConfig, is_strict_int


def _prepare_frame_pair(
    pred: torch.Tensor,
    target: torch.Tensor,
    channels: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate matching shapes/ranks and flatten (B, N, C, H, W) -> (B*N, C, H, W)."""
    if pred.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: pred {tuple(pred.shape)} != target {tuple(target.shape)}"
        )
    if pred.ndim == 5:
        b, n, c, h, w = pred.shape
        pred_4d = pred.reshape(b * n, c, h, w)
        target_4d = target.reshape(b * n, c, h, w)
    elif pred.ndim == 4:
        pred_4d = pred
        target_4d = target
    else:
        raise ValueError(f"Expected 4D or 5D tensor, got shape {tuple(pred.shape)}")

    if channels is not None and pred_4d.shape[1] != channels:
        raise ValueError(f"Expected {channels} channels, got {pred_4d.shape[1]}")
    return pred_4d, target_4d


class CharbonnierLoss(nn.Module):
    """Smooth robust L1 loss evaluated in float32: sqrt((pred - target)^2 + eps^2)."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        if (
            not isinstance(eps, (int, float))
            or isinstance(eps, bool)
            or not math.isfinite(eps)
            or eps <= 0.0
        ):
            raise ValueError(f"Charbonnier eps must be a finite float > 0, got {eps!r}")
        self.eps_sq = float(eps) ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_4d, target_4d = _prepare_frame_pair(pred, target)
        diff = pred_4d.float() - target_4d.float()
        return torch.sqrt(diff * diff + self.eps_sq).mean()


class LaplacianPyramidLoss(nn.Module):
    """Multi-scale Laplacian pyramid L1 loss preserving high-frequency image edges in float32."""

    kernel: torch.Tensor

    def __init__(self, levels: int = 4, channels: int = 3) -> None:
        super().__init__()
        if not is_strict_int(levels) or levels <= 0:
            raise ValueError(f"levels must be a positive int, got {levels!r}")
        if not is_strict_int(channels) or channels <= 0:
            raise ValueError(f"channels must be a positive int, got {channels!r}")
        self.levels = levels
        self.channels = channels

        kernel_1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        kernel = kernel_2d.view(1, 1, 5, 5).repeat(channels, 1, 1, 1)
        self.register_buffer("kernel", kernel, persistent=False)

    def _conv_gauss(self, img: torch.Tensor) -> torch.Tensor:
        """Apply separable 5x5 Gaussian smoothing with boundary-safe padding."""
        kernel = self.kernel.to(dtype=img.dtype, device=img.device)
        pad_mode = "reflect" if (img.shape[-2] >= 3 and img.shape[-1] >= 3) else "replicate"
        padded = F.pad(img, (2, 2, 2, 2), mode=pad_mode)
        return F.conv2d(padded, kernel, groups=self.channels)

    def _downsample(self, img: torch.Tensor) -> torch.Tensor:
        """Gaussian blur followed by 2x decimation."""
        return self._conv_gauss(img)[:, :, ::2, ::2]

    def _upsample(self, img: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        """Zero-stuff 2x upsample with 4.0 DC-gain Gaussian filter and odd-dim crop."""
        b, c, h, w = img.shape
        up = torch.zeros(b, c, h * 2, w * 2, dtype=img.dtype, device=img.device)
        up[:, :, ::2, ::2] = img
        blurred = self._conv_gauss(up) * 4.0
        th, tw = target_hw
        return blurred[:, :, :th, :tw]

    def _laplacian_pyramid(self, img: torch.Tensor) -> list[torch.Tensor]:
        """Decompose image into `levels` bandpass residuals plus lowest-frequency base."""
        pyramid: list[torch.Tensor] = []
        current = img
        for _ in range(self.levels):
            down = self._downsample(current)
            up = self._upsample(down, target_hw=(current.shape[-2], current.shape[-1]))
            pyramid.append(current - up)
            current = down
        pyramid.append(current)
        return pyramid

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_4d, target_4d = _prepare_frame_pair(pred, target, channels=self.channels)
        pred_f32 = pred_4d.float()
        target_f32 = target_4d.float()
        with torch.amp.autocast(pred_f32.device.type, enabled=False):
            pyr_pred = self._laplacian_pyramid(pred_f32)
            pyr_targ = self._laplacian_pyramid(target_f32)
            losses = [F.l1_loss(p, t) for p, t in zip(pyr_pred, pyr_targ, strict=True)]
            return torch.stack(losses).mean()


class PerceptualLoss(nn.Module):
    """Frozen LPIPS perceptual loss evaluated strictly in float32."""

    def __init__(self, net: str = "vgg") -> None:
        super().__init__()
        import lpips

        self.lpips_fn = lpips.LPIPS(net=net, verbose=False)
        self.lpips_fn.eval()
        for param in self.lpips_fn.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True) -> PerceptualLoss:
        """Keep the perceptual backbone permanently in eval mode."""
        super().train(False)
        self.lpips_fn.eval()
        return self

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_4d, target_4d = _prepare_frame_pair(pred, target, channels=3)
        pred_norm = pred_4d.float().clamp(0.0, 1.0) * 2.0 - 1.0
        target_norm = target_4d.float().clamp(0.0, 1.0) * 2.0 - 1.0
        with torch.amp.autocast(pred_norm.device.type, enabled=False):
            return self.lpips_fn(pred_norm, target_norm).mean()


class VGGStyleLoss(nn.Module):
    """Frozen multi-scale VGG-16 Gram-matrix style loss evaluated strictly in float32."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        backbone = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16]
        backbone.eval()
        for param in backbone.parameters():
            param.requires_grad_(False)
        self.slices = nn.ModuleList([backbone[:4], backbone[4:9], backbone[9:16]])
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def train(self, mode: bool = True) -> VGGStyleLoss:
        """Keep the VGG backbone permanently in eval mode."""
        super().train(False)
        self.slices.eval()
        return self

    @staticmethod
    def _gram_matrix(feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        flat = feat.reshape(b, c, h * w)
        return torch.bmm(flat, flat.transpose(1, 2)) / float(c * h * w)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_4d, target_4d = _prepare_frame_pair(pred, target, channels=3)
        mean = self.mean.to(device=pred_4d.device, dtype=torch.float32)
        std = self.std.to(device=pred_4d.device, dtype=torch.float32)
        p_feat = (pred_4d.float().clamp(0.0, 1.0) - mean) / std
        t_feat = (target_4d.float().clamp(0.0, 1.0) - mean) / std

        losses: list[torch.Tensor] = []
        with torch.amp.autocast(pred_4d.device.type, enabled=False):
            for stage in self.slices:
                p_feat = stage(p_feat)
                with torch.no_grad():
                    t_feat = stage(t_feat)
                losses.append(F.l1_loss(self._gram_matrix(p_feat), self._gram_matrix(t_feat)))
        return torch.stack(losses).mean()


class CompositeLoss(nn.Module):
    """Shared weighted composite loss (Charbonnier + Laplacian Pyramid + LPIPS + Gram Style)."""

    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        cfg.validate(patch_size=2**cfg.laplacian_levels + 1)
        self.charbonnier_weight = float(cfg.charbonnier_weight)
        self.laplacian_weight = float(cfg.laplacian_weight)
        self.perceptual_weight = float(cfg.perceptual_weight)
        self.style_weight = float(cfg.style_weight)

        self.charbonnier = CharbonnierLoss(eps=cfg.charbonnier_eps)
        self.laplacian = LaplacianPyramidLoss(levels=cfg.laplacian_levels)
        self.perceptual: PerceptualLoss | None = (
            PerceptualLoss(net=cfg.perceptual_net) if self.perceptual_weight > 0.0 else None
        )
        self.style: VGGStyleLoss | None = VGGStyleLoss() if self.style_weight > 0.0 else None

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        _prepare_frame_pair(pred, target, channels=3)
        total = pred.new_zeros((), dtype=torch.float32)
        metrics: dict[str, float] = {}

        terms: tuple[tuple[str, float, nn.Module | None], ...] = (
            ("loss/charbonnier", self.charbonnier_weight, self.charbonnier),
            ("loss/laplacian", self.laplacian_weight, self.laplacian),
            ("loss/perceptual", self.perceptual_weight, self.perceptual),
            ("loss/style", self.style_weight, self.style),
        )
        for key, weight, module in terms:
            if module is not None and weight > 0.0:
                val = module(pred, target).float()
                total = total + weight * val
                metrics[key] = val.detach().item()
            else:
                metrics[key] = 0.0

        metrics["loss/total"] = total.detach().item()
        return total, metrics


def compute_batch_psnr(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, int]:
    """Compute summed per-frame PSNR (dB) and frame count over clamped [0, 1] tensors."""
    pred_4d, target_4d = _prepare_frame_pair(pred, target, channels=3)
    mse = (
        (pred_4d.float().clamp(0.0, 1.0) - target_4d.float().clamp(0.0, 1.0))
        .square()
        .mean(dim=(-3, -2, -1))
        .clamp_min(1e-10)
    )
    psnr = -10.0 * torch.log10(mse)
    return float(psnr.sum().item()), int(psnr.numel())
