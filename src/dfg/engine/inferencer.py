"""Streaming 4x slow-motion video inferencer with tiling fusion and scene-cut detection."""

from __future__ import annotations

import contextlib
import gc
import math
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dfg.config import ExperimentConfig
from dfg.models import build_model, is_film_alias, is_torchscript_archive, load_film_model
from dfg.models.base import (
    BaseFrameGenerator,
    backward_warp,
    extract_central_pair,
    get_model_device,
    pad_to_multiple,
    unpad,
)
from dfg.video.ffmpeg_io import VideoFrameReader, VideoFrameWriter, VideoMetadata


@dataclass(frozen=True)
class InterpolationResult:
    """Summary metrics and metadata produced by VideoSlowMoInferencer.interpolate_video."""

    input_path: Path
    output_path: Path
    input_frames: int
    output_frames: int
    input_fps: float
    output_fps: float
    width: int
    height: int
    scene_cuts: int
    elapsed_sec: float
    peak_vram_mb: float
    tiles_per_interval: int


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve explicit device or default to CUDA when available."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_amp_dtype(amp_dtype: torch.dtype | str, device: torch.device) -> torch.dtype:
    """Resolve AMP precision cleanly, falling back safely on CPU or unsupported hardware."""
    if isinstance(amp_dtype, torch.dtype):
        if amp_dtype not in {torch.bfloat16, torch.float16, torch.float32}:
            raise ValueError(f"Unsupported amp_dtype {amp_dtype!r}")
        dtype = amp_dtype
    elif isinstance(amp_dtype, str):
        key = amp_dtype.strip().lower()
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        if key not in mapping:
            raise ValueError(f"Unsupported amp_dtype {amp_dtype!r}")
        dtype = mapping[key]
    else:
        raise ValueError(f"Unsupported amp_dtype {amp_dtype!r}")

    if device.type != "cuda":
        return torch.float32
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        return torch.float16
    return dtype


def autocast_context(device: torch.device, amp_dtype: torch.dtype) -> Any:
    """Return CUDA AMP autocast context when running lower-precision inference on CUDA."""
    if device.type == "cuda" and amp_dtype != torch.float32:
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


def parse_tile_size(tile_mode: str | int | None) -> int | str | None:
    """Parse CLI/UI tiling mode ('auto', 'off'/'none', or integer >= 64)."""
    if tile_mode is None:
        return None
    if isinstance(tile_mode, bool):
        raise ValueError("tile_size cannot be a boolean; use 'auto', 'off', or an integer >= 64.")
    if isinstance(tile_mode, int):
        if tile_mode < 64:
            raise ValueError(f"tile_size must be >= 64, 'auto', or 'off'; got {tile_mode}")
        return tile_mode
    key = str(tile_mode).strip().lower()
    if key in {"", "off", "none", "disabled"}:
        return None
    if key == "auto":
        return "auto"
    try:
        parsed = int(key)
    except ValueError as exc:
        raise ValueError(
            f"Invalid tiling option {tile_mode!r}; use 'auto', 'off', or an integer >= 64."
        ) from exc
    if parsed < 64:
        raise ValueError(f"tile_size must be >= 64, 'auto', or 'off'; got {parsed}")
    return parsed


def release_model(model: BaseFrameGenerator | None) -> None:
    """Move model weights off CUDA and clear cached allocator memory between runs."""
    if model is not None:
        with contextlib.suppress(Exception):
            model.to("cpu")
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_effective_tile_size(
    tile_size: int | str | None,
    height: int,
    width: int,
) -> int | None:
    """Resolve explicit or `'auto'` spatial tile size (`768px` above 1080p)."""
    if tile_size == "auto":
        return 768 if (max(height, width) > 1920 or min(height, width) > 1088) else None
    assert not isinstance(tile_size, str)
    return tile_size


def estimate_total_frames(meta: VideoMetadata) -> int | None:
    """Estimate total input frame count from probed video metadata."""
    if meta.nb_frames is not None and meta.nb_frames > 0:
        return int(meta.nb_frames)
    if meta.duration_sec is not None and meta.duration_sec > 0.0 and meta.fps > 0.0:
        return max(1, int(round(meta.duration_sec * meta.fps)))
    return None


def estimate_total_intervals(meta: VideoMetadata) -> int | None:
    """Estimate total inter-frame intervals (`max(1, N - 1)`) from probed video metadata."""
    n_frames = estimate_total_frames(meta)
    if n_frames is None:
        return None
    return max(1, n_frames - 1)


def discover_run_checkpoints(runs_dir: str | Path) -> list[Path]:
    """Resolve one checkpoint per run subdir (`best_psnr.pt` > `best_lpips.pt` > `last.pt`)."""
    base = Path(runs_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {base}")

    discovered: list[Path] = []
    priority_names = ("best_psnr.pt", "best_lpips.pt", "last.pt")
    for sub in sorted(p for p in base.iterdir() if p.is_dir()):
        for name in priority_names:
            candidate = sub / name
            if candidate.is_file():
                discovered.append(candidate)
                break

    if not discovered:
        for name in priority_names:
            candidate = base / name
            if candidate.is_file():
                discovered.append(candidate)
                break
    if not discovered:
        discovered.extend(sorted(base.glob("*.pt")))

    if not discovered:
        raise FileNotFoundError(
            f"No checkpoints found in {base} "
            "(expected <run_dir>/{best_psnr.pt,best_lpips.pt,last.pt})."
        )
    return discovered


def read_checkpoint_model_spec(checkpoint_path: str | Path) -> tuple[str, int]:
    """Read `(arch, context_frames)` from checkpoint metadata without instantiating GPU tensors."""
    if is_film_alias(checkpoint_path):
        return "film", 2
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if is_torchscript_archive(path):
        return "film", 2
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("config"), dict):
        raise ValueError(f"Checkpoint {checkpoint_path} is missing config metadata")
    model_cfg = ckpt["config"].get("model")
    if (
        not isinstance(model_cfg, dict)
        or "arch" not in model_cfg
        or "context_frames" not in model_cfg
    ):
        raise ValueError(f"Checkpoint {checkpoint_path} is missing config.model metadata")
    return str(model_cfg["arch"]), int(model_cfg["context_frames"])


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str | None = None,
) -> tuple[BaseFrameGenerator, ExperimentConfig]:
    """Load an ExperimentConfig and eval-mode model cleanly from a training or FILM checkpoint."""
    target_device = resolve_device(device)
    if is_film_alias(checkpoint_path) or is_torchscript_archive(checkpoint_path):
        film_model = load_film_model(checkpoint_path, device=target_device)
        cfg = ExperimentConfig()
        cfg.model.context_frames = film_model.context_frames
        cfg.train.amp_dtype = "fp32" if film_model._runtime_dtype() == torch.float32 else "fp16"
        return film_model, cfg

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "config" not in ckpt or "model_state" not in ckpt:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is missing required 'config' or 'model_state'"
        )
    if not isinstance(ckpt["config"], dict):
        raise ValueError(f"Checkpoint {checkpoint_path} contains malformed 'config'")

    cfg = ExperimentConfig.from_dict(ckpt["config"])
    model = build_model(
        arch=cfg.model.arch,
        context_frames=cfg.model.context_frames,
        base_channels=cfg.model.base_channels,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(target_device)
    model.eval()
    model.requires_grad_(False)
    return model, cfg


def _tile_axis_intervals(length: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    if length <= tile:
        return [(0, length)]
    stride = tile - overlap
    intervals: list[tuple[int, int]] = []
    pos = 0
    while True:
        if pos + tile >= length:
            end_box = (length - tile, length)
            if not intervals or intervals[-1] != end_box:
                intervals.append(end_box)
            break
        intervals.append((pos, pos + tile))
        pos += stride
    return intervals


def compute_tile_grid(
    height: int,
    width: int,
    tile_size: int | None,
    overlap: int = 64,
) -> list[tuple[int, int, int, int]]:
    """Compute overlapping (y0, y1, x0, x1) tiles covering (height, width)."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Frame dimensions must be positive; got ({height}, {width})")
    if tile_size is None:
        return [(0, height, 0, width)]
    if tile_size < 64:
        raise ValueError(f"tile_size must be >= 64 to fit model stride alignment; got {tile_size}")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(
            f"tile_overlap ({overlap}) must satisfy 0 <= overlap < tile_size ({tile_size})"
        )
    if height <= tile_size and width <= tile_size:
        return [(0, height, 0, width)]

    ys = _tile_axis_intervals(height, tile_size, overlap)
    xs = _tile_axis_intervals(width, tile_size, overlap)
    return [(y0, y1, x0, x1) for y0, y1 in ys for x0, x1 in xs]


def _axis_cosine_weight(
    start: int,
    end: int,
    full_len: int,
    overlap: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    span = end - start
    weight = torch.ones(span, dtype=torch.float32, device=device)
    if overlap <= 0 or span <= 1:
        return weight

    ramp = min(overlap, span // 2)
    if ramp <= 0:
        return weight

    u = (torch.arange(ramp, dtype=torch.float32, device=device) + 0.5) / ramp
    if start > 0:
        weight[:ramp] = 0.5 * (1.0 - torch.cos(math.pi * u))
    if end < full_len:
        weight[span - ramp :] *= 0.5 * (1.0 + torch.cos(math.pi * u))
    return weight


def build_tile_weight_2d(
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    full_h: int,
    full_w: int,
    overlap: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Build a strictly positive 2D raised-cosine tile weight map with flat image edges."""
    wy = _axis_cosine_weight(y0, y1, full_h, overlap, device=device)
    wx = _axis_cosine_weight(x0, x1, full_w, overlap, device=device)
    return (wy[:, None] * wx[None, :]).view(1, 1, y1 - y0, x1 - x0)


def compute_scene_cut_score(frame_a: torch.Tensor, frame_b: torch.Tensor, bins: int = 16) -> float:
    """Compute a [0, 1] dissimilarity score mixing pixel MAD and 1D CDF histogram EMD."""
    if bins <= 0:
        raise ValueError(f"bins must be > 0; got {bins}")
    if frame_a.shape != frame_b.shape or frame_a.ndim != 3 or frame_a.shape[0] != 3:
        raise ValueError(
            f"Expected two (3, H, W) frames with matching shapes; got {tuple(frame_a.shape)} vs {tuple(frame_b.shape)}"
        )
    if frame_a.shape[-2] <= 0 or frame_a.shape[-1] <= 0:
        raise ValueError(
            f"Frames must have non-empty spatial dimensions; got {tuple(frame_a.shape)}"
        )
    a = frame_a.detach().float().clamp(0.0, 1.0)
    b = frame_b.detach().float().clamp(0.0, 1.0)
    mad = float((a - b).abs().mean().item())

    idx_a = torch.clamp((a * float(bins)).long(), 0, bins - 1)
    idx_b = torch.clamp((b * float(bins)).long(), 0, bins - 1)
    n_pix = float(a.shape[-2] * a.shape[-1])
    emd_sum = 0.0
    cdf_norm = float(max(1, bins - 1))
    for c in range(3):
        ha = torch.bincount(idx_a[c].reshape(-1), minlength=bins).float() / n_pix
        hb = torch.bincount(idx_b[c].reshape(-1), minlength=bins).float() / n_pix
        cdf_a = torch.cumsum(ha, dim=0)
        cdf_b = torch.cumsum(hb, dim=0)
        emd_sum += float((cdf_a - cdf_b).abs().sum().item()) / cdf_norm
    hist_dist = emd_sum / 3.0
    return 0.5 * mad + 0.5 * hist_dist


def is_scene_cut(
    frame_a: torch.Tensor,
    frame_b: torch.Tensor,
    threshold: float | None = 0.35,
) -> bool:
    """Return True if frame_a -> frame_b exceeds the scene-cut dissimilarity threshold."""
    if threshold is None or math.isnan(threshold) or threshold <= 0.0:
        return False
    return compute_scene_cut_score(frame_a, frame_b) >= threshold


def _frame_to_chw_float(frame: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Normalize numpy HWC or torch CHW/HWC frame into float32 (3, H, W) on CPU in [0, 1]."""
    if isinstance(frame, torch.Tensor):
        t = frame.detach().cpu()
        if t.ndim == 3 and t.shape[2] == 3 and t.shape[0] != 3:
            t = t.permute(2, 0, 1)
        elif t.ndim != 3 or t.shape[0] != 3:
            raise ValueError(f"Expected 3-channel frame tensor; got shape {tuple(t.shape)}")
        if t.dtype == torch.uint8:
            return t.float() / 255.0
        return t.float().clamp(0.0, 1.0)

    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB frame array; got shape {arr.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
    if arr.dtype == np.uint8:
        return tensor.float() / 255.0
    return tensor.float().clamp(0.0, 1.0)


def _chw_float_to_uint8_hwc(frame: torch.Tensor) -> np.ndarray:
    """Convert float32 (3, H, W) tensor in [0, 1] into contiguous uint8 (H, W, 3) array."""
    clipped = (frame.detach().cpu().float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    return np.ascontiguousarray(clipped.permute(1, 2, 0).numpy())


def _next_validated_frame(
    it: Iterator[np.ndarray | torch.Tensor],
    ref_shape: tuple[int, ...] | None,
    stats_dict: dict[str, int],
) -> torch.Tensor | None:
    raw = next(it, None)
    if raw is None:
        return None
    tensor = _frame_to_chw_float(raw)
    if ref_shape is not None and tensor.shape != ref_shape:
        raise ValueError(f"Inconsistent frame shapes: {tuple(tensor.shape)} != {ref_shape}")
    stats_dict["input_frames"] = stats_dict.get("input_frames", 0) + 1
    return tensor


def iter_context_windows(
    frames: Iterable[np.ndarray | torch.Tensor],
    *,
    context_frames: int,
    scene_threshold: float | None = 0.35,
    stats: dict[str, int] | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
    """Stream (current_frame, K-frame interval anchors_or_None) with boundary reflection."""
    if context_frames not in {2, 4}:
        raise ValueError(f"context_frames must be 2 or 4; got {context_frames}")

    stats_dict = stats if stats is not None else {}
    stats_dict["input_frames"] = 0

    it = iter(frames)
    f0 = _next_validated_frame(it, None, stats_dict)
    if f0 is None:
        raise ValueError("Input video/frame stream contains 0 frames")
    ref_shape = tuple(f0.shape)

    f1 = _next_validated_frame(it, ref_shape, stats_dict)
    if f1 is None:
        yield f0, None
        return

    if context_frames == 2:
        prev_f = f0
        curr_f: torch.Tensor | None = f1
        while curr_f is not None:
            yield prev_f, torch.stack([prev_f, curr_f], dim=0)
            prev_f = curr_f
            curr_f = _next_validated_frame(it, ref_shape, stats_dict)
        yield prev_f, None
        return

    f_prev = f0
    f_curr = f0
    f_next = f1
    pending_after = _next_validated_frame(it, ref_shape, stats_dict)
    while True:
        f_after_raw = pending_after if pending_after is not None else f_next
        anchor_0 = f_curr if is_scene_cut(f_prev, f_curr, scene_threshold) else f_prev
        anchor_3 = f_next if is_scene_cut(f_next, f_after_raw, scene_threshold) else f_after_raw
        yield f_curr, torch.stack([anchor_0, f_curr, f_next, anchor_3], dim=0)

        if pending_after is None:
            yield f_next, None
            break

        f_prev = f_curr
        f_curr = f_next
        f_next = pending_after
        pending_after = _next_validated_frame(it, ref_shape, stats_dict)


def _gradient_magnitude(tensor: torch.Tensor) -> torch.Tensor:
    """Compute per-pixel horizontal+vertical finite-difference edge magnitude."""
    if tensor.shape[-1] < 2 or tensor.shape[-2] < 2:
        return torch.zeros_like(tensor[:, :1])
    gx = (tensor[:, :, :, 1:] - tensor[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
    gy = (tensor[:, :, 1:, :] - tensor[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
    return F.pad(gx, (0, 1, 0, 0)) + F.pad(gy, (0, 0, 0, 1))


def _morphological_close(mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Fill interior holes inside foreground motion masks without dilating outer edges."""
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size, 1, pad)
    return -F.max_pool2d(-dilated, kernel_size, 1, pad)


def suppress_static_background_bleed(
    anchors: torch.Tensor,
    pred_frames: torch.Tensor,
    *,
    flows: torch.Tensor | None = None,
    timesteps: tuple[float, float, float] = (0.25, 0.5, 0.75),
) -> torch.Tensor:
    """Lock genuinely stationary pixels against coarse optical-flow bleed and subpixel shimmer."""
    squeeze_batch = pred_frames.ndim == 4
    anc_5d = anchors.unsqueeze(0) if anchors.ndim == 4 else anchors
    pred_5d = pred_frames.unsqueeze(0) if pred_frames.ndim == 4 else pred_frames
    flows_5d = (flows.unsqueeze(0) if flows.ndim == 4 else flows) if flows is not None else None

    if anc_5d.ndim != 5 or pred_5d.ndim != 5:
        raise ValueError(
            f"Expected 4D/5D anchors and pred_frames; got {tuple(anchors.shape)} and {tuple(pred_frames.shape)}"
        )

    dev = pred_5d.device
    anc_f = anc_5d.to(device=dev, dtype=torch.float32)
    pred_f = pred_5d.to(dtype=torch.float32)
    _, _, _, h, w = anc_f.shape

    i0, i1 = extract_central_pair(anc_f)
    b0 = F.avg_pool2d(F.avg_pool2d(i0, 5, 1, 2), 5, 1, 2)
    b1 = F.avg_pool2d(F.avg_pool2d(i1, 5, 1, 2), 5, 1, 2)
    d_blur = (b0 - b1).abs().mean(dim=1, keepdim=True)
    d_struct = (_gradient_magnitude(b0) - _gradient_magnitude(b1)).abs()

    # Keep intensity-only gating tight so low-contrast panning motion isn't linear-blended.
    quiet_strict = ((0.0045 - d_blur) / 0.0020).clamp(0.0, 1.0) * (
        (0.005 - d_struct) / 0.003
    ).clamp(0.0, 1.0)

    # Close interior holes (e.g. uniform overlapping skin) inside strong motion regions without
    # expanding outward boundaries onto adjacent stationary textures.
    fg_strong = ((d_blur - 0.025) / 0.025).clamp(0.0, 1.0)
    fg_clean = -F.max_pool2d(-fg_strong, 3, 1, 1)
    if h >= 8 and w >= 8:
        fg_low = F.avg_pool2d(fg_clean, 4, 4)
        fg_closed = F.interpolate(
            _morphological_close(fg_low, kernel_size=11),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
    else:
        fg_closed = fg_clean

    if flows_5d is not None:
        flows_f = flows_5d.to(device=dev, dtype=torch.float32)
        raw_anchor_err = F.avg_pool2d((i0 - i1).abs().mean(dim=1, keepdim=True), 3, 1, 1)
    else:
        flows_f = raw_anchor_err = None

    gated_frames: list[torch.Tensor] = []
    for ti, tv in enumerate(timesteps):
        if flows_f is not None and raw_anchor_err is not None:
            f_t = flows_f[:, ti]
            flow_mag = torch.maximum(
                f_t[:, :2].pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8).sqrt(),
                f_t[:, 2:4].pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8).sqrt(),
            )
            no_flow = ((0.8 - flow_mag) / 0.5).clamp(0.0, 1.0) * ((0.010 - d_blur) / 0.005).clamp(
                0.0, 1.0
            )
            w0 = backward_warp(i0, f_t[:, :2])
            w1 = backward_warp(i1, f_t[:, 2:4])
            warp_err = F.avg_pool2d((w0 - w1).abs().mean(dim=1, keepdim=True), 3, 1, 1)
            warp_worse = ((warp_err - raw_anchor_err - 0.0025) / 0.006).clamp(0.0, 1.0)
            warp_worse = F.avg_pool2d(F.max_pool2d(warp_worse, 5, 1, 2), 3, 1, 1)
            static_struct = ((0.012 - d_struct) / 0.007).clamp(0.0, 1.0)
            outside_fg = (
                (1.0 - fg_closed) * ((0.040 - d_blur) / 0.020).clamp(0.0, 1.0) * static_struct
            )
            s_conf = torch.maximum(quiet_strict, torch.maximum(no_flow, warp_worse * outside_fg))
        else:
            s_conf = quiet_strict

        s_conf = s_conf * (1.0 - fg_closed)
        static_ref = (1.0 - float(tv)) * i0 + float(tv) * i1
        gated_frames.append(s_conf * static_ref + (1.0 - s_conf) * pred_f[:, ti])

    out = torch.stack(gated_frames, dim=1).clamp(0.0, 1.0)
    return out[0] if squeeze_batch else out


class VideoSlowMoInferencer:
    """Memory-safe 4x slow-motion inferencer supporting tiling, boundaries, and scene cuts."""

    def __init__(
        self,
        model: BaseFrameGenerator,
        *,
        device: torch.device | str | None = None,
        amp_dtype: torch.dtype | str = "bf16",
        tile_size: int | str | None = "auto",
        tile_overlap: int = 64,
        scene_threshold: float | None = 0.35,
        static_gate: bool = True,
    ) -> None:
        if device is None:
            has_tensors = (
                next(model.parameters(), None) is not None
                or next(model.buffers(), None) is not None
            )
            self.device = get_model_device(model) if has_tensors else resolve_device(None)
        else:
            self.device = resolve_device(device)
            model.to(self.device)

        self.model = model
        self.model.eval()
        self.context_frames = int(model.context_frames)
        self.amp_dtype = resolve_amp_dtype(amp_dtype, self.device)

        if isinstance(tile_size, str):
            if tile_size.lower() != "auto":
                raise ValueError(f"tile_size string must be 'auto'; got {tile_size!r}")
            self.tile_size: int | str | None = "auto"
        elif tile_size is not None and tile_size <= 0:
            self.tile_size = None
        else:
            if tile_size is not None and tile_size < 64:
                raise ValueError(f"tile_size must be >= 64 or None/'auto'; got {tile_size}")
            self.tile_size = tile_size

        if tile_overlap < 0:
            raise ValueError(f"tile_overlap must be non-negative; got {tile_overlap}")
        tile_limit = 768 if self.tile_size == "auto" else self.tile_size
        if tile_limit is not None and tile_overlap >= tile_limit:
            raise ValueError(
                f"tile_overlap ({tile_overlap}) must be strictly less than tile_size ({tile_limit})"
            )
        self.tile_overlap = int(tile_overlap)
        self.scene_threshold = scene_threshold
        self.static_gate = bool(static_gate)

    def _resolve_tile_size(self, height: int, width: int) -> int | None:
        return resolve_effective_tile_size(self.tile_size, height, width)

    def interpolate_interval(self, anchors: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Interpolate [t=0.25, 0.50, 0.75] for a single (K, 3, H, W) or (1, K, 3, H, W) window."""
        if anchors.ndim == 5:
            if anchors.shape[0] != 1:
                raise ValueError(f"Expected batch size 1; got shape {tuple(anchors.shape)}")
            anchors_4d = anchors[0]
        elif anchors.ndim == 4:
            anchors_4d = anchors
        else:
            raise ValueError(f"Expected 4D or 5D anchors tensor; got {tuple(anchors.shape)}")

        if anchors_4d.shape[0] != self.context_frames or anchors_4d.shape[1] != 3:
            raise ValueError(
                f"Expected anchors shape ({self.context_frames}, 3, H, W); "
                f"got {tuple(anchors_4d.shape)}"
            )

        _, _, height, width = anchors_4d.shape
        central_idx = 0 if self.context_frames == 2 else 1
        frame_0 = anchors_4d[central_idx]
        frame_1 = anchors_4d[central_idx + 1]

        if is_scene_cut(frame_0, frame_1, threshold=self.scene_threshold):
            repeated = (
                frame_0.detach().cpu().float().clamp(0.0, 1.0).unsqueeze(0).repeat(3, 1, 1, 1)
            )
            return repeated, True

        eff_tile_size = self._resolve_tile_size(height, width)
        tiles = compute_tile_grid(height, width, tile_size=eff_tile_size, overlap=self.tile_overlap)

        def _apply_static_gate(
            anchors_dev: torch.Tensor, pred_3: torch.Tensor, flows_3: torch.Tensor | None
        ) -> torch.Tensor:
            if not self.static_gate:
                return pred_3
            return suppress_static_background_bleed(anchors_dev, pred_3, flows=flows_3)

        def _run_untiled() -> torch.Tensor:
            batch_anchors = anchors_4d.unsqueeze(0).to(self.device, non_blocking=True)
            padded, orig_hw = pad_to_multiple(batch_anchors, multiple=64)
            with autocast_context(self.device, self.amp_dtype):
                out = self.model.predict_interval(padded)
            pred_3 = unpad(out.frames, orig_hw)[0].float().clamp(0.0, 1.0)
            flows_3 = unpad(out.flows, orig_hw)[0].float() if out.flows is not None else None
            return _apply_static_gate(batch_anchors, pred_3, flows_3).cpu()

        with torch.inference_mode():
            if len(tiles) == 1 and tiles[0] == (0, height, 0, width):
                try:
                    return _run_untiled(), False
                except torch.OutOfMemoryError:
                    if self.tile_size != "auto" or max(height, width) <= 768:
                        raise
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    tiles = compute_tile_grid(
                        height, width, tile_size=768, overlap=self.tile_overlap
                    )

            accum = torch.zeros(3, 3, height, width, dtype=torch.float32, device=self.device)
            flow_accum: torch.Tensor | None = None
            weight_sum = torch.zeros(1, 1, height, width, dtype=torch.float32, device=self.device)
            anchors_dev = anchors_4d.unsqueeze(0).to(self.device, non_blocking=True)

            for y0, y1, x0, x1 in tiles:
                tile_anchors = anchors_dev[:, :, :, y0:y1, x0:x1]
                padded, orig_hw = pad_to_multiple(tile_anchors, multiple=64)
                with autocast_context(self.device, self.amp_dtype):
                    out = self.model.predict_interval(padded)
                tile_pred = unpad(out.frames, orig_hw)[0].float()
                w2d = build_tile_weight_2d(
                    y0,
                    y1,
                    x0,
                    x1,
                    height,
                    width,
                    self.tile_overlap,
                    device=self.device,
                )
                accum[:, :, y0:y1, x0:x1] += tile_pred * w2d
                if self.static_gate and out.flows is not None:
                    if flow_accum is None:
                        flow_accum = torch.zeros(
                            3, 4, height, width, dtype=torch.float32, device=self.device
                        )
                    tile_flows = unpad(out.flows, orig_hw)[0].float()
                    flow_accum[:, :, y0:y1, x0:x1] += tile_flows * w2d
                weight_sum[:, :, y0:y1, x0:x1] += w2d

            blended = (accum / weight_sum.clamp_min(1e-6)).clamp(0.0, 1.0)
            blended_flows = (
                (flow_accum / weight_sum.clamp_min(1e-6)) if flow_accum is not None else None
            )
            return _apply_static_gate(anchors_dev, blended, blended_flows).cpu(), False

    def iter_interpolated_frames(
        self,
        frames: Iterable[np.ndarray | torch.Tensor],
        *,
        stats: dict[str, int] | None = None,
        progress_callback: Callable[[int, int | None], None] | None = None,
        total_intervals: int | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield 4*N - 3 RGB uint8 frames streaming over an arbitrary frame iterable."""
        stats_dict = stats if stats is not None else {}
        stats_dict["output_frames"] = 0
        stats_dict["scene_cuts"] = 0
        stats_dict["intervals_done"] = 0

        for anchor_frame, interval_anchors in iter_context_windows(
            frames,
            context_frames=self.context_frames,
            scene_threshold=self.scene_threshold,
            stats=stats_dict,
        ):
            yield _chw_float_to_uint8_hwc(anchor_frame)
            stats_dict["output_frames"] += 1
            if interval_anchors is None:
                continue
            interp_3, cut = self.interpolate_interval(interval_anchors)
            if cut:
                stats_dict["scene_cuts"] += 1
            stats_dict["intervals_done"] += 1
            if progress_callback is not None:
                done = stats_dict["intervals_done"]
                total = max(total_intervals, done) if total_intervals is not None else None
                progress_callback(done, total)
            for idx in range(3):
                yield _chw_float_to_uint8_hwc(interp_3[idx])
                stats_dict["output_frames"] += 1

    def interpolate_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        output_fps: float | None = None,
        crf: int = 18,
        codec: str = "libx264",
        slow_audio: bool = False,
        progress_callback: Callable[[int, int | None], None] | None = None,
    ) -> InterpolationResult:
        """Stream an input video file through 4x slow-motion interpolation and encode MP4 output."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        t_start = time.perf_counter()
        stats: dict[str, int] = {}

        with VideoFrameReader(input_path, as_float=False) as reader:
            meta = reader.meta
            target_fps = float(output_fps) if output_fps is not None else float(meta.fps)
            eff_tile = self._resolve_tile_size(meta.height, meta.width)
            tiles = compute_tile_grid(
                meta.height,
                meta.width,
                tile_size=eff_tile,
                overlap=self.tile_overlap,
            )
            total_intervals = estimate_total_intervals(meta)
            if progress_callback is not None:
                progress_callback(0, total_intervals)

            audio_tempo: float | None = None
            if slow_audio and meta.has_audio:
                # Output has ~4x frames; scale audio tempo proportionally to playback speed ratio.
                audio_tempo = 0.25 * (target_fps / meta.fps)

            with VideoFrameWriter(
                output_path,
                width=meta.width,
                height=meta.height,
                fps=target_fps,
                codec=codec,
                crf=crf,
                audio_source=meta.path if audio_tempo is not None else None,
                audio_tempo=audio_tempo,
            ) as writer:
                for out_frame in self.iter_interpolated_frames(
                    reader,
                    stats=stats,
                    progress_callback=progress_callback,
                    total_intervals=total_intervals,
                ):
                    writer.write_frame(out_frame)
                out_w = writer.encoded_width
                out_h = writer.encoded_height

        if progress_callback is not None:
            done = max(1, stats.get("intervals_done", 0))
            progress_callback(done, done)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(self.device) / (1024**2))
        else:
            peak_vram_mb = 0.0

        elapsed = time.perf_counter() - t_start
        return InterpolationResult(
            input_path=meta.path,
            output_path=Path(output_path),
            input_frames=stats["input_frames"],
            output_frames=stats["output_frames"],
            input_fps=meta.fps,
            output_fps=target_fps,
            width=out_w,
            height=out_h,
            scene_cuts=stats["scene_cuts"],
            elapsed_sec=elapsed,
            peak_vram_mb=peak_vram_mb,
            tiles_per_interval=len(tiles),
        )
