"""Quantitative VFI evaluation metrics (PSNR, SSIM, LPIPS, temporal flicker) and model profiler."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dfg.config import is_strict_int
from dfg.data.dataset import HighFPSSequenceDataset, shutdown_dataloader_workers
from dfg.engine.inferencer import (
    autocast_context,
    load_model_from_checkpoint,
    release_model,
    resolve_amp_dtype,
    resolve_device,
)
from dfg.losses.composite import PerceptualLoss, _prepare_frame_pair, compute_batch_psnr
from dfg.models.base import (
    BaseFrameGenerator,
    count_parameters,
    estimate_macs,
    extract_central_pair,
    get_model_device,
    pad_to_multiple,
    unpad,
)

_CLASS_TO_ARCH: dict[str, str] = {
    "FLAVRNet": "flavr",
    "IFNet": "ifnet",
    "EMAVFINet": "emavfi",
}


def _model_arch_name(model: BaseFrameGenerator) -> str:
    explicit = getattr(model, "arch", None)
    if isinstance(explicit, str) and explicit:
        return explicit
    cls_name = type(model).__name__
    return _CLASS_TO_ARCH.get(cls_name, cls_name)


@dataclass(frozen=True)
class ModelProfile:
    """Efficiency profile for a VFI architecture at a target spatial resolution."""

    arch: str
    context_frames: int
    params: int
    params_m: float
    macs: int
    gmacs: float
    height: int
    width: int
    latency_ms_per_interval: float
    interpolated_fps: float
    output_fps_4x: float
    peak_vram_mb: float


@dataclass(frozen=True)
class EvalMetrics:
    """Full quantitative benchmark metrics for a trained VFI checkpoint."""

    checkpoint_path: Path
    arch: str
    context_frames: int
    split: str
    num_samples: int
    num_frames_evaluated: int
    psnr: float
    ssim: float
    lpips: float
    temporal_flicker: float
    params: int
    params_m: float
    macs: int
    gmacs: float
    latency_ms_per_interval: float
    output_fps_4x: float
    peak_vram_mb: float
    profile_height: int
    profile_width: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark metrics to plain JSON-compatible dictionary."""
        data = asdict(self)
        data["checkpoint_path"] = str(self.checkpoint_path)
        return data


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute mean per-frame PSNR (dB) over clamped [0, 1] 4D or 5D tensors."""
    total, count = compute_batch_psnr(pred, target)
    return total / max(1, count)


def _gaussian_window_2d(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - (window_size - 1) / 2.0
    gauss_1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    gauss_1d = gauss_1d / gauss_1d.sum()
    kernel_2d = torch.outer(gauss_1d, gauss_1d)
    kernel_2d = kernel_2d / kernel_2d.sum()
    return (
        kernel_2d.view(1, 1, window_size, window_size)
        .expand(channels, 1, window_size, window_size)
        .contiguous()
    )


def _compute_batch_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    window_size: int = 11,
    sigma: float = 1.5,
) -> tuple[float, int]:
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError(f"SSIM window_size must be a positive odd integer; got {window_size}")
    if sigma <= 0.0:
        raise ValueError(f"SSIM sigma must be > 0; got {sigma}")
    pred_4d, target_4d = _prepare_frame_pair(pred, target, channels=3)
    if min(pred_4d.shape) <= 0:
        raise ValueError(f"SSIM inputs must be non-empty; got shape {tuple(pred_4d.shape)}")
    x = pred_4d.detach().float().clamp(0.0, 1.0)
    y = target_4d.detach().float().clamp(0.0, 1.0)
    _, c, h, w = x.shape

    eff_k = min(window_size, h, w)
    if eff_k % 2 == 0:
        eff_k = max(1, eff_k - 1)
    pad = eff_k // 2

    with torch.amp.autocast(x.device.type, enabled=False):
        if pad > 0:
            pad_mode = "reflect" if (h > pad and w > pad) else "replicate"
            x = F.pad(x, (pad, pad, pad, pad), mode=pad_mode)
            y = F.pad(y, (pad, pad, pad, pad), mode=pad_mode)

        kernel = _gaussian_window_2d(eff_k, sigma, c, x.device)
        mu_x = F.conv2d(x, kernel, padding=0, groups=c)
        mu_y = F.conv2d(y, kernel, padding=0, groups=c)

        mu_x2 = mu_x.square()
        mu_y2 = mu_y.square()
        mu_xy = mu_x * mu_y

        sigma_x2 = (F.conv2d(x * x, kernel, padding=0, groups=c) - mu_x2).clamp_min(0.0)
        sigma_y2 = (F.conv2d(y * y, kernel, padding=0, groups=c) - mu_y2).clamp_min(0.0)
        sigma_xy = F.conv2d(x * y, kernel, padding=0, groups=c) - mu_xy

        c1 = 0.01**2
        c2 = 0.03**2
        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_map = num / den.clamp_min(1e-12)
        per_frame = ssim_map.mean(dim=(-3, -2, -1))
    return float(per_frame.sum().item()), int(per_frame.numel())


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute Wang et al. Gaussian-windowed SSIM over [0, 1] 4D or 5D tensors."""
    total, count = _compute_batch_ssim(pred, target, window_size=window_size, sigma=sigma)
    return total / max(1, count)


def compute_lpips(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    net: Literal["vgg", "alex"] = "vgg",
    lpips_fn: PerceptualLoss | None = None,
) -> float:
    """Compute perceptual LPIPS distance using frozen Alex/VGG backbone in float32."""
    pred_4d, target_4d = _prepare_frame_pair(pred, target, channels=3)
    fn = lpips_fn if lpips_fn is not None else PerceptualLoss(net=net)
    fn = fn.to(pred_4d.device)
    with torch.inference_mode():
        val = fn(pred_4d.float().clamp(0.0, 1.0), target_4d.float().clamp(0.0, 1.0))
    return float(val.item())


def compute_temporal_flicker_error(pred_seq: torch.Tensor, target_seq: torch.Tensor) -> float:
    """Compute mean absolute difference of consecutive inter-frame L1 temporal deltas."""
    if pred_seq.shape != target_seq.shape:
        raise ValueError(
            f"Sequence shape mismatch: pred {tuple(pred_seq.shape)} vs target {tuple(target_seq.shape)}"
        )
    if pred_seq.ndim == 4:
        p = pred_seq.unsqueeze(0)
        g = target_seq.unsqueeze(0)
    elif pred_seq.ndim == 5:
        p = pred_seq
        g = target_seq
    else:
        raise ValueError(
            f"Expected 4D (T,3,H,W) or 5D (B,T,3,H,W) sequence; got {tuple(pred_seq.shape)}"
        )

    if p.shape[0] <= 0 or p.shape[1] < 2 or p.shape[2] != 3 or p.shape[3] <= 0 or p.shape[4] <= 0:
        raise ValueError(
            f"Sequence must be non-empty with >= 2 frames and 3 channels; got {tuple(p.shape)}"
        )

    p_f = p.detach().float().clamp(0.0, 1.0)
    g_f = g.detach().float().clamp(0.0, 1.0)
    diff_pred = (p_f[:, 1:] - p_f[:, :-1]).abs()
    diff_gt = (g_f[:, 1:] - g_f[:, :-1]).abs()
    return float((diff_pred - diff_gt).abs().mean().item())


def profile_model(
    model: BaseFrameGenerator,
    hw: tuple[int, int] = (720, 1280),
    *,
    warmup: int = 3,
    iters: int = 10,
    device: torch.device | str | None = None,
    amp_dtype: torch.dtype | str = "bf16",
) -> ModelProfile:
    """Measure parameters, MACs, steady-state interval latency, 4x FPS, and peak VRAM."""
    if len(hw) != 2 or hw[0] <= 0 or hw[1] <= 0:
        raise ValueError(f"hw must be positive (height, width); got {hw}")
    if iters <= 0:
        raise ValueError(f"iters must be positive; got {iters}")

    orig_device = get_model_device(model)
    dev = resolve_device(device)
    model_was_training = model.training
    moved = dev != orig_device
    if moved:
        model = model.to(dev)
    model.eval()
    dtype = resolve_amp_dtype(amp_dtype, dev)
    h, w = int(hw[0]), int(hw[1])

    params = count_parameters(model, trainable_only=False)
    macs = estimate_macs(model, height=h, width=w, device=dev)

    anchors = torch.rand(1, model.context_frames, 3, h, w, device=dev)
    padded, _ = pad_to_multiple(anchors, multiple=64)
    del anchors

    try:
        with torch.inference_mode():
            for _ in range(max(0, warmup)):
                with autocast_context(dev, dtype):
                    _ = model.predict_interval(padded)

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)

            t0 = time.perf_counter()
            for _ in range(iters):
                with autocast_context(dev, dtype):
                    _ = model.predict_interval(padded)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            elapsed = time.perf_counter() - t0
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
        )
    finally:
        del padded
        if model_was_training:
            model.train()
        if moved:
            model.to(orig_device)

    latency_ms = (elapsed / float(iters)) * 1000.0
    sec_per_interval = max(elapsed / float(iters), 1e-9)

    return ModelProfile(
        arch=_model_arch_name(model),
        context_frames=int(model.context_frames),
        params=params,
        params_m=params / 1e6,
        macs=macs,
        gmacs=macs / 1e9,
        height=h,
        width=w,
        latency_ms_per_interval=latency_ms,
        interpolated_fps=3.0 / sec_per_interval,
        output_fps_4x=4.0 / sec_per_interval,
        peak_vram_mb=peak_vram_mb,
    )


def select_balanced_clip_indices(
    dataset: HighFPSSequenceDataset,
    samples_per_clip: int,
) -> list[int]:
    """Deterministically select up to `samples_per_clip` evenly spaced indices per clip."""
    if not is_strict_int(samples_per_clip) or samples_per_clip <= 0:
        raise ValueError(f"samples_per_clip must be a positive int, got {samples_per_clip!r}")

    by_clip: dict[str, list[int]] = {}
    for idx, sample in enumerate(dataset.samples):
        by_clip.setdefault(sample.clip_id, []).append(idx)

    selected: list[int] = []
    for idxs in by_clip.values():
        if len(idxs) <= samples_per_clip:
            selected.extend(idxs)
        elif samples_per_clip == 1:
            selected.append(idxs[len(idxs) // 2])
        else:
            step = (len(idxs) - 1) / float(samples_per_clip - 1)
            selected.extend(idxs[int(round(i * step))] for i in range(samples_per_clip))
    return selected


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    split: str = "test",
    temporal_stride: int | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    max_batches: int | None = None,
    samples_per_clip: int | None = None,
    patch_size: int | None = None,
    lpips_net: Literal["vgg", "alex"] = "vgg",
    device: torch.device | str | None = None,
    profile_hw: tuple[int, int] = (256, 256),
    per_clip_out: dict[str, dict[str, float]] | None = None,
    profile_override: ModelProfile | None = None,
) -> EvalMetrics:
    """Evaluate a trained checkpoint on a manifest split and profile throughput/VRAM."""
    if temporal_stride is not None and (
        not is_strict_int(temporal_stride) or temporal_stride < 4 or temporal_stride % 4 != 0
    ):
        raise ValueError(
            f"temporal_stride must be a positive multiple of 4, got {temporal_stride!r}"
        )
    if samples_per_clip is not None and (
        not is_strict_int(samples_per_clip) or samples_per_clip <= 0
    ):
        raise ValueError(f"samples_per_clip must be a positive int, got {samples_per_clip!r}")
    dev = resolve_device(device)
    model: BaseFrameGenerator | None = None
    loader: DataLoader[Any] | None = None
    lpips_fn: PerceptualLoss | None = None

    try:
        model, cfg = load_model_from_checkpoint(checkpoint_path, device=dev)
        dtype = resolve_amp_dtype(cfg.train.amp_dtype, dev)
        eff_stride = temporal_stride if temporal_stride is not None else cfg.data.temporal_stride

        ds = HighFPSSequenceDataset(
            manifest_path=manifest_path if manifest_path is not None else cfg.data.manifest_path,
            split=split,
            context_frames=cfg.model.context_frames,
            temporal_stride=eff_stride,
            patch_size=patch_size,
            augment=False,
            align_bounds_to_k4=True,
            allow_empty=False,
        )
        eval_ds: Any = (
            Subset(ds, select_balanced_clip_indices(ds, samples_per_clip))
            if samples_per_clip is not None
            else ds
        )
        # Default to batch_size=1 on full-frame evaluation so variable-res sets and 1080p frames are safe.
        eval_batch_size = (
            batch_size
            if batch_size is not None
            else (1 if patch_size is None else cfg.train.batch_size)
        )
        loader = DataLoader(
            eval_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers if num_workers is not None else cfg.data.num_workers,
            pin_memory=(dev.type == "cuda"),
        )

        lpips_fn = PerceptualLoss(net=lpips_net).to(dev)

        psnr_sum = 0.0
        ssim_sum = 0.0
        lpips_sum = 0.0
        flicker_sum = 0.0
        frame_count = 0
        sample_count = 0
        clip_accum: dict[str, dict[str, float]] = {}

        try:
            with torch.inference_mode():
                for b_idx, batch in enumerate(loader):
                    if max_batches is not None and b_idx >= max_batches:
                        break
                    anchors = batch["anchors"].to(dev, non_blocking=True)
                    targets = batch["targets"].to(dev, non_blocking=True)
                    clip_ids = batch["clip_id"]
                    bsz = int(anchors.shape[0])

                    padded, orig_hw = pad_to_multiple(anchors, multiple=64)
                    with autocast_context(dev, dtype):
                        pred = model.predict_interval(padded).frames
                    del padded
                    pred = unpad(pred, orig_hw)
                    if not torch.isfinite(pred).all():
                        raise RuntimeError("Non-finite prediction encountered during evaluation")
                    pred = pred.float().clamp(0.0, 1.0)
                    targets_f = targets.float().clamp(0.0, 1.0)
                    del targets

                    b_psnr, b_cnt = compute_batch_psnr(pred, targets_f)
                    b_ssim, _ = _compute_batch_ssim(pred, targets_f)
                    # Score LPIPS per timestep slice to cap peak VRAM on high-resolution frames.
                    n_steps = pred.shape[1]
                    b_lpips = sum(
                        compute_lpips(pred[:, t_idx], targets_f[:, t_idx], lpips_fn=lpips_fn)
                        for t_idx in range(n_steps)
                    ) / float(n_steps)

                    i0, i1 = extract_central_pair(anchors.float().clamp(0.0, 1.0))
                    del anchors
                    pred_seq = torch.cat([i0.unsqueeze(1), pred, i1.unsqueeze(1)], dim=1)
                    gt_seq = torch.cat([i0.unsqueeze(1), targets_f, i1.unsqueeze(1)], dim=1)
                    b_flicker = compute_temporal_flicker_error(pred_seq, gt_seq)

                    if per_clip_out is not None:
                        for s_idx in range(bsz):
                            cid = str(clip_ids[s_idx])
                            acc = clip_accum.setdefault(
                                cid,
                                {
                                    "psnr_sum": 0.0,
                                    "ssim_sum": 0.0,
                                    "lpips_sum": 0.0,
                                    "flicker_sum": 0.0,
                                    "frames": 0.0,
                                    "samples": 0.0,
                                },
                            )
                            if bsz == 1:
                                s_psnr, s_cnt, s_ssim, s_lpips, s_flicker = (
                                    b_psnr,
                                    b_cnt,
                                    b_ssim,
                                    b_lpips,
                                    b_flicker,
                                )
                            else:
                                p_i = pred[s_idx : s_idx + 1]
                                g_i = targets_f[s_idx : s_idx + 1]
                                s_psnr, s_cnt = compute_batch_psnr(p_i, g_i)
                                s_ssim, _ = _compute_batch_ssim(p_i, g_i)
                                s_lpips = sum(
                                    compute_lpips(p_i[:, t_idx], g_i[:, t_idx], lpips_fn=lpips_fn)
                                    for t_idx in range(n_steps)
                                ) / float(n_steps)
                                s_flicker = compute_temporal_flicker_error(
                                    pred_seq[s_idx : s_idx + 1],
                                    gt_seq[s_idx : s_idx + 1],
                                )
                            acc["psnr_sum"] += s_psnr
                            acc["ssim_sum"] += s_ssim
                            acc["lpips_sum"] += s_lpips * s_cnt
                            acc["flicker_sum"] += s_flicker
                            acc["frames"] += float(s_cnt)
                            acc["samples"] += 1.0

                    del i0, i1, pred, targets_f, pred_seq, gt_seq

                    psnr_sum += b_psnr
                    ssim_sum += b_ssim
                    lpips_sum += b_lpips * b_cnt
                    flicker_sum += b_flicker * bsz
                    frame_count += b_cnt
                    sample_count += bsz
        finally:
            if loader is not None:
                shutdown_dataloader_workers(loader)
                loader = None
            if lpips_fn is not None:
                lpips_fn.cpu()
                del lpips_fn
                lpips_fn = None
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        if sample_count <= 0 or frame_count <= 0:
            raise RuntimeError(f"Evaluation on split={split!r} processed 0 samples")

        if per_clip_out is not None:
            per_clip_out.clear()
            for cid, acc in sorted(clip_accum.items()):
                n_f = max(1.0, acc["frames"])
                n_s = max(1.0, acc["samples"])
                per_clip_out[cid] = {
                    "num_samples": int(acc["samples"]),
                    "num_frames": int(acc["frames"]),
                    "psnr": acc["psnr_sum"] / n_f,
                    "ssim": acc["ssim_sum"] / n_f,
                    "lpips": acc["lpips_sum"] / n_f,
                    "temporal_flicker": acc["flicker_sum"] / n_s,
                }

        prof = (
            profile_override
            if profile_override is not None
            else profile_model(
                model,
                hw=profile_hw,
                warmup=3,
                iters=8,
                device=dev,
                amp_dtype=cfg.train.amp_dtype,
            )
        )

        return EvalMetrics(
            checkpoint_path=Path(checkpoint_path),
            arch=_model_arch_name(model),
            context_frames=cfg.model.context_frames,
            split=split,
            num_samples=sample_count,
            num_frames_evaluated=frame_count,
            psnr=psnr_sum / frame_count,
            ssim=ssim_sum / frame_count,
            lpips=lpips_sum / frame_count,
            temporal_flicker=flicker_sum / sample_count,
            params=prof.params,
            params_m=prof.params_m,
            macs=prof.macs,
            gmacs=prof.gmacs,
            latency_ms_per_interval=prof.latency_ms_per_interval,
            output_fps_4x=prof.output_fps_4x,
            peak_vram_mb=prof.peak_vram_mb,
            profile_height=prof.height,
            profile_width=prof.width,
        )
    finally:
        release_model(model)
