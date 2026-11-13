"""Unified composite loss: Charbonnier L1 + Multi-Scale Laplacian Pyramid + frozen LPIPS."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dfg.config import LossConfig


def _flatten_frames(tensor: torch.Tensor) -> torch.Tensor:
    """Flatten (B, N, C, H, W) -> (B*N, C, H, W) or pass through (B, C, H, W)."""
    if tensor.ndim == 5:
        b, n, c, h, w = tensor.shape
        return tensor.reshape(b * n, c, h, w)
    if tensor.ndim == 4:
        return tensor
    raise ValueError(f"Expected 4D or 5D tensor, got shape {tuple(tensor.shape)}")


class CharbonnierLoss(nn.Module):
    """Smooth robust L1 loss: sqrt((pred - target)^2 + eps^2)."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        if eps <= 0.0:
            raise ValueError(f"Charbonnier eps must be > 0, got {eps}")
        self.eps_sq = float(eps) ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = _flatten_frames(pred) - _flatten_frames(target)
        return torch.sqrt(diff * diff + self.eps_sq).mean()


class LaplacianPyramidLoss(nn.Module):
    """Multi-scale Laplacian pyramid L1 loss preserving high-frequency image edges."""

    def __init__(self, levels: int = 4, channels: int = 3) -> None:
        super().__init__()
        if levels <= 0:
            raise ValueError(f"levels must be >= 1, got {levels}")
        self.levels = levels
        self.channels = channels

        kernel_1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        kernel = kernel_2d.view(1, 1, 5, 5).repeat(channels, 1, 1, 1)
        self.register_buffer("kernel", kernel, persistent=False)

    def _conv_gauss(self, img: torch.Tensor) -> torch.Tensor:
        kernel = self.kernel.to(dtype=img.dtype, device=img.device)
        padded = F.pad(img, (2, 2, 2, 2), mode="reflect")
        return F.conv2d(padded, kernel, groups=self.channels)

    def _downsample(self, img: torch.Tensor) -> torch.Tensor:
        return self._conv_gauss(img)[:, :, ::2, ::2]

    def _upsample(self, img: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        b, c, h, w = img.shape
        up = torch.zeros(b, c, h * 2, w * 2, dtype=img.dtype, device=img.device)
        up[:, :, ::2, ::2] = img
        blurred = self._conv_gauss(up) * 4.0
        th, tw = target_hw
        return blurred[:, :, :th, :tw]

    def _laplacian_pyramid(self, img: torch.Tensor) -> list[torch.Tensor]:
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
        pred_4d = _flatten_frames(pred).float()
        target_4d = _flatten_frames(target).float()
        pyr_pred = self._laplacian_pyramid(pred_4d)
        pyr_targ = self._laplacian_pyramid(target_4d)
        losses = [F.l1_loss(p, t) for p, t in zip(pyr_pred, pyr_targ, strict=True)]
        return sum(losses) / len(losses)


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
        pred_4d = _flatten_frames(pred).float().clamp(0.0, 1.0) * 2.0 - 1.0
        target_4d = _flatten_frames(target).float().clamp(0.0, 1.0) * 2.0 - 1.0
        with torch.amp.autocast(pred_4d.device.type, enabled=False):
            return self.lpips_fn(pred_4d, target_4d).mean()


class CompositeLoss(nn.Module):
    """Shared weighted composite loss (Charbonnier + Laplacian Pyramid + optional LPIPS)."""

    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.charbonnier_weight = float(cfg.charbonnier_weight)
        self.laplacian_weight = float(cfg.laplacian_weight)
        self.perceptual_weight = float(cfg.perceptual_weight)

        self.charbonnier = CharbonnierLoss(eps=cfg.charbonnier_eps)
        self.laplacian = LaplacianPyramidLoss(levels=cfg.laplacian_levels)
        self.perceptual: PerceptualLoss | None = (
            PerceptualLoss(net=cfg.perceptual_net) if self.perceptual_weight > 0.0 else None
        )

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if pred.shape != target.shape:
            raise ValueError(
                f"Shape mismatch in CompositeLoss: pred {tuple(pred.shape)} != target {tuple(target.shape)}"
            )
        total = pred.new_zeros((), dtype=torch.float32)
        metrics: dict[str, float] = {}

        if self.charbonnier_weight > 0.0:
            c_loss = self.charbonnier(pred, target).float()
            total = total + self.charbonnier_weight * c_loss
            metrics["loss/charbonnier"] = float(c_loss.detach().item())
        else:
            metrics["loss/charbonnier"] = 0.0

        if self.laplacian_weight > 0.0:
            l_loss = self.laplacian(pred, target).float()
            total = total + self.laplacian_weight * l_loss
            metrics["loss/laplacian"] = float(l_loss.detach().item())
        else:
            metrics["loss/laplacian"] = 0.0

        if self.perceptual is not None and self.perceptual_weight > 0.0:
            p_loss = self.perceptual(pred, target).float()
            total = total + self.perceptual_weight * p_loss
            metrics["loss/perceptual"] = float(p_loss.detach().item())
        else:
            metrics["loss/perceptual"] = 0.0

        metrics["loss/total"] = float(total.detach().item())
        return total, metrics
