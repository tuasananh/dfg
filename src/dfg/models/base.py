"""Shared VFI model base contract, coordinate warping, padding, and timestep embeddings."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dfg.config import VALID_CONTEXT_FRAMES, is_strict_int


@dataclass
class ModelOutput:
    """Standardized output returned by every dfg frame generator."""

    frames: torch.Tensor
    flows: torch.Tensor | None = None
    masks: torch.Tensor | None = None
    aux: dict[str, torch.Tensor] | None = None


def pad_to_multiple(x: torch.Tensor, multiple: int = 64) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad trailing (H, W) dimensions of a 4D or 5D tensor to multiples of `multiple`."""
    if x.ndim not in {4, 5}:
        raise ValueError(f"pad_to_multiple expects 4D or 5D tensor, got shape {tuple(x.shape)}")
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")

    orig_h, orig_w = x.shape[-2], x.shape[-1]
    pad_h = (multiple - orig_h % multiple) % multiple
    pad_w = (multiple - orig_w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (orig_h, orig_w)

    if x.ndim == 5:
        b, k, c, h, w = x.shape
        flat = x.reshape(b * k, c, h, w)
        padded = F.pad(flat, (0, pad_w, 0, pad_h), mode="replicate")
        return padded.reshape(b, k, c, h + pad_h, w + pad_w), (orig_h, orig_w)

    padded = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return padded, (orig_h, orig_w)


def unpad(x: torch.Tensor, orig_hw: tuple[int, int]) -> torch.Tensor:
    """Crop trailing (H, W) dimensions of a tensor back to `orig_hw`."""
    orig_h, orig_w = orig_hw
    return x[..., :orig_h, :orig_w]


def extract_central_pair(anchors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract endpoint pair (I_0, I_1) from (B, K, C, H, W) anchors with K ∈ {2, 4}."""
    k = anchors.shape[1]
    if k == 2:
        return anchors[:, 0], anchors[:, 1]
    if k == 4:
        return anchors[:, 1], anchors[:, 2]
    raise ValueError(f"Expected K ∈ {{2, 4}} anchor frames, got K={k}")


def linear_blend_anchor(anchors: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Compute (1 - t) * I_0 + t * I_1 for batched scalar timestep t of shape (B,)."""
    i0, i1 = extract_central_pair(anchors)
    w = t.to(device=anchors.device, dtype=anchors.dtype).view(-1, 1, 1, 1)
    return (1.0 - w) * i0 + w * i1


def normalize_timesteps(
    t: float | torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize scalar or 1D/2D tensor timestep into shape (B,) on target device/dtype."""
    if isinstance(t, (int, float)):
        return torch.full((batch_size,), float(t), device=device, dtype=dtype)
    t_tensor = t.to(device=device, dtype=dtype).reshape(-1)
    if t_tensor.numel() == 1:
        return t_tensor.expand(batch_size)
    if t_tensor.numel() != batch_size:
        raise ValueError(f"Expected scalar or length-{batch_size} timesteps, got {tuple(t.shape)}")
    return t_tensor


_GRID_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def _get_base_grid(
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return cached normalized coordinate grid (1, H, W, 2) in [-1, 1] for align_corners=True."""
    key = (height, width, str(device), dtype)
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached

    xs = (
        torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32)
        if width > 1
        else torch.zeros(1, device=device, dtype=torch.float32)
    )
    ys = (
        torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32)
        if height > 1
        else torch.zeros(1, device=device, dtype=torch.float32)
    )
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).to(dtype=dtype)
    if len(_GRID_CACHE) > 64:
        _GRID_CACHE.clear()
    _GRID_CACHE[key] = grid
    return grid


def backward_warp(src: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward-warp 4D tensor `src` (B, C, H, W) using pixel-offset `flow` (B, 2, H, W)."""
    if src.ndim != 4 or flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError(
            f"Expected src (B, C, H, W) and flow (B, 2, H, W), got {tuple(src.shape)} and {tuple(flow.shape)}"
        )
    if src.shape[-2:] != flow.shape[-2:]:
        raise ValueError(
            f"Spatial mismatch in backward_warp: src {src.shape[-2:]} != flow {flow.shape[-2:]}"
        )

    _, _, h, w = src.shape
    base = _get_base_grid(h, w, device=src.device, dtype=torch.float32)
    flow_f32 = flow.float()

    dx_norm = flow_f32[:, 0:1] / ((w - 1) / 2.0) if w > 1 else torch.zeros_like(flow_f32[:, 0:1])
    dy_norm = flow_f32[:, 1:2] / ((h - 1) / 2.0) if h > 1 else torch.zeros_like(flow_f32[:, 1:2])
    norm_offset = torch.cat((dx_norm, dy_norm), dim=1).permute(0, 2, 3, 1)
    sample_grid = base + norm_offset

    # Run grid_sample in matching src dtype (bf16/fp32); cast grid cleanly.
    return F.grid_sample(
        src,
        sample_grid.to(dtype=src.dtype),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


class TimestepEmbedding(nn.Module):
    """Sinusoidal Fourier embedding + 2-layer MLP mapping scalar t ∈ [0, 1] to (B, embed_dim)."""

    freqs: torch.Tensor

    def __init__(self, embed_dim: int, num_frequencies: int = 32) -> None:
        super().__init__()
        self.num_frequencies = num_frequencies
        freqs = torch.exp(
            torch.linspace(0.0, math.log(1000.0), num_frequencies, dtype=torch.float32)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(num_frequencies * 2, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_col = t.float().reshape(-1, 1)
        angles = t_col * self.freqs.to(device=t.device, dtype=torch.float32).unsqueeze(0) * math.pi
        fourier = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        return self.mlp(fourier.to(dtype=self.mlp[0].weight.dtype))


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count total (or trainable) scalar parameters in a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def estimate_macs(
    model: BaseFrameGenerator,
    height: int = 256,
    width: int = 256,
    device: torch.device | None = None,
) -> int:
    """Estimate Conv2d/Conv3d/Linear MACs for one 4x predict_interval call via forward hooks."""
    target_device = device or next(model.parameters()).device
    total_macs = 0
    handles: list[Any] = []

    def _conv_hook(mod: nn.Conv2d | nn.Conv3d, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_macs
        if isinstance(out, torch.Tensor):
            # out elements * kernel_ops_per_output_element
            k_ops = 1
            for k in mod.kernel_size:
                k_ops *= k
            macs_per_out = (mod.in_channels // mod.groups) * k_ops
            total_macs += out.numel() * macs_per_out

    def _linear_hook(mod: nn.Linear, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_macs
        if isinstance(out, torch.Tensor):
            total_macs += out.numel() * mod.in_features

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d)):
            handles.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hook))

    was_training = model.training
    try:
        model.eval()
        dummy = torch.zeros(1, model.context_frames, 3, height, width, device=target_device)
        with torch.no_grad():
            model.predict_interval(dummy, timesteps=(0.25, 0.5, 0.75))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return int(total_macs)


class BaseFrameGenerator(nn.Module, ABC):
    """Abstract base class enforcing standardized 4x and arbitrary-t VFI contracts."""

    supports_arbitrary_t: bool = True

    def __init__(self, context_frames: int) -> None:
        super().__init__()
        if not is_strict_int(context_frames) or context_frames not in VALID_CONTEXT_FRAMES:
            raise ValueError(f"context_frames must be 2 or 4, got {context_frames!r}")
        self.context_frames = context_frames

    def _validate_anchors(self, anchors: torch.Tensor) -> None:
        if anchors.ndim != 5 or anchors.shape[1] != self.context_frames or anchors.shape[2] != 3:
            raise ValueError(
                f"Expected anchors shape (B, {self.context_frames}, 3, H, W), "
                f"got {tuple(anchors.shape)}"
            )

    def encode_context(self, padded_anchors: torch.Tensor) -> Any:
        """Optionally precompute anchor features once before querying multiple timesteps."""
        return None

    @abstractmethod
    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        """Predict single intermediate frame at batched timestep `t` on 64-padded anchors."""

    def predict_at_t(
        self,
        anchors: torch.Tensor,
        t: float | torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        """Predict 1 frame at timestep `t`, returning ModelOutput with frames (B, 1, 3, H, W)."""
        self._validate_anchors(anchors)
        padded_anchors, orig_hw = pad_to_multiple(anchors, multiple=64)
        t_vec = normalize_timesteps(t, anchors.shape[0], anchors.device, anchors.dtype)
        ctx = cached_context if cached_context is not None else self.encode_context(padded_anchors)
        out = self._forward_at_t(padded_anchors, t_vec, cached_context=ctx)
        return ModelOutput(
            frames=unpad(out.frames, orig_hw),
            flows=unpad(out.flows, orig_hw) if out.flows is not None else None,
            masks=unpad(out.masks, orig_hw) if out.masks is not None else None,
            aux=out.aux,
        )

    def predict_interval(
        self,
        anchors: torch.Tensor,
        timesteps: tuple[float, ...] = (0.25, 0.5, 0.75),
    ) -> ModelOutput:
        """Predict all intermediate frames in [I_0, I_1] with cached context encoding."""
        self._validate_anchors(anchors)
        padded_anchors, orig_hw = pad_to_multiple(anchors, multiple=64)
        ctx = self.encode_context(padded_anchors)

        frames_list: list[torch.Tensor] = []
        flows_list: list[torch.Tensor] = []
        masks_list: list[torch.Tensor] = []

        for t_val in timesteps:
            t_vec = normalize_timesteps(t_val, anchors.shape[0], anchors.device, anchors.dtype)
            out = self._forward_at_t(padded_anchors, t_vec, cached_context=ctx)
            frames_list.append(out.frames)
            if out.flows is not None:
                flows_list.append(out.flows)
            if out.masks is not None:
                masks_list.append(out.masks)

        frames = unpad(torch.cat(frames_list, dim=1), orig_hw)
        flows = unpad(torch.cat(flows_list, dim=1), orig_hw) if flows_list else None
        masks = unpad(torch.cat(masks_list, dim=1), orig_hw) if masks_list else None
        return ModelOutput(frames=frames, flows=flows, masks=masks)
