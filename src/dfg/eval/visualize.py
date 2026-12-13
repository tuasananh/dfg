"""Capstone visualizations: HSV flow wheels, error heatmaps, MP4 comparison grids, and Pareto plots."""

from __future__ import annotations

import contextlib
import csv
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from dfg.engine.inferencer import (
    autocast_context,
    build_tile_weight_2d,
    compute_tile_grid,
    estimate_total_frames,
    estimate_total_intervals,
    is_scene_cut,
    iter_context_windows,
    parse_tile_size,
    resolve_amp_dtype,
    resolve_device,
    resolve_effective_tile_size,
)
from dfg.eval.metrics import EvalMetrics
from dfg.models.base import (
    BaseFrameGenerator,
    extract_central_pair,
    get_model_device,
    pad_to_multiple,
    unpad,
)
from dfg.video.ffmpeg_io import VideoFrameReader, VideoFrameWriter


def _to_hwc_float01(frame: np.ndarray | torch.Tensor) -> np.ndarray:
    """Normalize (3,H,W) or (H,W,3) numpy/torch image into float32 (H,W,3) in [0, 1]."""
    if isinstance(frame, torch.Tensor):
        t = frame.detach().cpu()
        if t.ndim == 3 and t.shape[0] == 3 and t.shape[2] != 3:
            t = t.permute(1, 2, 0)
        elif t.ndim != 3 or t.shape[2] != 3:
            raise ValueError(f"Expected 3-channel image tensor; got shape {tuple(t.shape)}")
        arr = t.float().numpy()
        if frame.dtype == torch.uint8:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)

    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB array; got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return (arr.astype(np.float32) / 255.0).clip(0.0, 1.0)
    return np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)


def flow_to_rgb(flow: np.ndarray | torch.Tensor, *, max_flow: float | None = None) -> np.ndarray:
    """Colorize 2D optical flow (2,H,W) or (H,W,2) via an HSV direction-magnitude wheel."""
    if max_flow is not None and (not math.isfinite(max_flow) or max_flow <= 0.0):
        raise ValueError(f"max_flow must be positive and finite or None; got {max_flow}")
    if isinstance(flow, torch.Tensor):
        arr = flow.detach().cpu().float().numpy()
    else:
        arr = np.asarray(flow, dtype=np.float32)

    if arr.ndim == 3 and arr.shape[0] == 2 and arr.shape[2] != 2:
        arr = np.transpose(arr, (1, 2, 0))
    elif arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f"Expected flow shape (2, H, W) or (H, W, 2); got {arr.shape}")

    dx = arr[..., 0]
    dy = arr[..., 1]
    mag = np.hypot(dx, dy)
    peak = float(mag.max()) if mag.size > 0 else 0.0
    if max_flow is not None:
        scale = float(max_flow)
    elif peak > 1e-6:
        scale = peak
    else:
        return np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)

    angle = np.mod(np.arctan2(dy, dx), 2.0 * math.pi)
    hsv = np.empty((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = np.clip((angle / (2.0 * math.pi)) * 180.0, 0.0, 179.0).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip((mag / scale) * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def render_error_heatmap(
    pred: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
    *,
    amplify: float = 5.0,
) -> np.ndarray:
    """Render amplified |pred - target| L1 error map with Matplotlib's inferno colormap."""
    p = _to_hwc_float01(pred)
    g = _to_hwc_float01(target)
    if p.shape != g.shape:
        raise ValueError(f"Frame shape mismatch for error heatmap: {p.shape} vs {g.shape}")
    err = np.clip(np.abs(p - g).mean(axis=-1) * float(amplify), 0.0, 1.0)
    cmap = matplotlib.colormaps["inferno"]
    rgb_f = cmap(err)[..., :3]
    return np.ascontiguousarray(np.rint(rgb_f * 255.0).clip(0.0, 255.0).astype(np.uint8))


def draw_panel_banner(
    frame_rgb: np.ndarray,
    label: str,
    *,
    banner_height: int = 28,
) -> np.ndarray:
    """Attach a crisp dark header banner above an RGB uint8 frame without occluding content."""
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB uint8 frame; got shape {frame_rgb.shape}")
    if banner_height <= 0:
        raise ValueError(f"banner_height must be positive; got {banner_height}")
    if frame_rgb.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 RGB frame for banner overlay; got dtype {frame_rgb.dtype}"
        )
    _, w, _ = frame_rgb.shape
    bar = np.full((banner_height, w, 3), fill_value=(24, 28, 36), dtype=np.uint8)
    cv2.putText(
        bar,
        label,
        (8, max(16, banner_height - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, frame_rgb])


def _grid_dimensions(num_panels: int) -> tuple[int, int]:
    if num_panels <= 0 or num_panels > 6:
        raise ValueError(f"Comparison grid supports 1..6 panels; got {num_panels}")
    if num_panels <= 3:
        return 1, num_panels
    if num_panels == 4:
        return 2, 2
    return 2, 3


def render_comparison_grid_video(
    panel_videos: dict[str, str | Path],
    output_path: str | Path,
    *,
    fps: float | None = None,
    crf: int = 18,
    banner_height: int = 28,
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> Path:
    """Render 1..6 synchronized labeled MP4 videos into a multi-panel comparison grid MP4."""
    if not panel_videos:
        raise ValueError("panel_videos mapping must not be empty")

    labels = list(panel_videos.keys())
    paths = [Path(p) for p in panel_videos.values()]
    nrows, ncols = _grid_dimensions(len(labels))

    with contextlib.ExitStack() as stack:
        readers = [stack.enter_context(VideoFrameReader(p, as_float=False)) for p in paths]
        base_meta = readers[0].meta
        est_counts = [c for c in (estimate_total_frames(r.meta) for r in readers) if c is not None]
        total_frames = min(est_counts) if est_counts else None
        if progress_callback is not None:
            progress_callback(0, total_frames)

        cell_h = base_meta.height + banner_height
        cell_w = base_meta.width
        grid_h = nrows * cell_h
        grid_w = ncols * cell_w
        out_fps = float(fps) if fps is not None else float(base_meta.fps)

        writer = stack.enter_context(
            VideoFrameWriter(
                output_path,
                width=grid_w,
                height=grid_h,
                fps=out_fps,
                crf=crf,
            )
        )

        for frames_tuple in zip(*readers, strict=False):
            canvas = np.full((grid_h, grid_w, 3), fill_value=(18, 20, 26), dtype=np.uint8)
            for idx, (label, frame) in enumerate(zip(labels, frames_tuple, strict=True)):
                if frame.shape[0] != base_meta.height or frame.shape[1] != base_meta.width:
                    frame = cv2.resize(
                        frame,
                        (base_meta.width, base_meta.height),
                        interpolation=cv2.INTER_AREA,
                    )
                panel = draw_panel_banner(frame, label, banner_height=banner_height)
                r, c = divmod(idx, ncols)
                y0, x0 = r * cell_h, c * cell_w
                canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = panel
            writer.write_frame(canvas)
            if progress_callback is not None:
                done = writer.frames_written
                total = max(total_frames, done) if total_frames is not None else None
                progress_callback(done, total)

        if writer.frames_written <= 0:
            raise ValueError("No overlapping frames found across comparison videos")
        final_frames = writer.frames_written

    if progress_callback is not None:
        progress_callback(final_frames, final_frames)
    return Path(output_path)


def render_error_heatmap_video(
    pred_video: str | Path,
    gt_video: str | Path,
    output_path: str | Path,
    *,
    amplify: float = 5.0,
    side_by_side: bool = True,
    fps: float | None = None,
    crf: int = 18,
    banner_height: int = 28,
) -> Path:
    """Render an amplified residual error heatmap MP4 (optionally side-by-side with Pred & GT)."""
    with contextlib.ExitStack() as stack:
        pred_reader = stack.enter_context(VideoFrameReader(pred_video, as_float=False))
        gt_reader = stack.enter_context(VideoFrameReader(gt_video, as_float=False))
        meta = pred_reader.meta
        if gt_reader.meta.width != meta.width or gt_reader.meta.height != meta.height:
            raise ValueError(
                f"Resolution mismatch: pred ({meta.width}x{meta.height}) vs "
                f"gt ({gt_reader.meta.width}x{gt_reader.meta.height})"
            )

        out_fps = float(fps) if fps is not None else float(meta.fps)
        out_w = meta.width * 3 if side_by_side else meta.width
        out_h = (meta.height + banner_height) if side_by_side else meta.height
        writer = stack.enter_context(
            VideoFrameWriter(output_path, width=out_w, height=out_h, fps=out_fps, crf=crf)
        )

        for pf, gf in zip(pred_reader, gt_reader, strict=False):
            heat = render_error_heatmap(pf, gf, amplify=amplify)
            if side_by_side:
                frame_out = np.hstack(
                    [
                        draw_panel_banner(pf, "Predicted", banner_height=banner_height),
                        draw_panel_banner(gf, "Ground Truth", banner_height=banner_height),
                        draw_panel_banner(
                            heat, f"|Pred - GT| x{amplify:g}", banner_height=banner_height
                        ),
                    ]
                )
            else:
                frame_out = heat
            writer.write_frame(frame_out)

        if writer.frames_written <= 0:
            raise ValueError("No overlapping frames found between predicted and GT videos")

    return Path(output_path)


def _write_interval_frames(
    writer: VideoFrameWriter,
    frames_rgb: list[np.ndarray],
    *,
    sync_4x: bool,
) -> None:
    if sync_4x:
        writer.write_frame(frames_rgb[0])
        for rgb in frames_rgb:
            writer.write_frame(rgb)
    else:
        writer.write_frame(frames_rgb[0])


def _predict_flows_and_masks(
    model: BaseFrameGenerator,
    interval_anchors: torch.Tensor,
    *,
    dev: torch.device,
    dtype: torch.dtype,
    sync_4x: bool,
    need_mask: bool,
    tile_size: int | str | None,
    tile_overlap: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run flow (t->0) and optional occlusion mask inference with optional tiled blending."""
    _, _, height, width = interval_anchors.shape
    eff_tile = resolve_effective_tile_size(tile_size, height, width)
    tiles = compute_tile_grid(height, width, tile_size=eff_tile, overlap=tile_overlap)
    t_mid = torch.tensor([[0.5]], dtype=torch.float32, device=dev) if not sync_4x else None

    def _run_patch(anchors_4d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch = anchors_4d.unsqueeze(0).to(dev, non_blocking=True)
        padded, orig_hw = pad_to_multiple(batch, multiple=64)
        with autocast_context(dev, dtype):
            out = model.predict_interval(padded) if sync_4x else model.predict_at_t(padded, t_mid)
        if out.flows is None:
            raise ValueError(
                f"Model architecture {type(model).__name__} does not expose optical flow tensors"
            )
        flow_f32 = unpad(out.flows, orig_hw)[0, :, :2].float()
        mask_f32 = (
            unpad(out.masks, orig_hw)[0, :, :1].float().clamp(0.0, 1.0)
            if (need_mask and out.masks is not None)
            else None
        )
        return flow_f32, mask_f32

    if len(tiles) == 1 and tiles[0] == (0, height, 0, width):
        flow_f32, mask_f32 = _run_patch(interval_anchors)
        return flow_f32.cpu(), (mask_f32[:, 0].cpu() if mask_f32 is not None else None)

    n_steps = 3 if sync_4x else 1
    flow_accum = torch.zeros(n_steps, 2, height, width, dtype=torch.float32, device=dev)
    mask_accum = (
        torch.zeros(n_steps, 1, height, width, dtype=torch.float32, device=dev)
        if need_mask
        else None
    )
    weight_sum = torch.zeros(1, 1, height, width, dtype=torch.float32, device=dev)
    saw_mask = False

    for y0, y1, x0, x1 in tiles:
        t_flow, t_mask = _run_patch(interval_anchors[:, :, y0:y1, x0:x1])
        w2d = build_tile_weight_2d(y0, y1, x0, x1, height, width, tile_overlap, device=dev)
        flow_accum[:, :, y0:y1, x0:x1] += t_flow * w2d
        if mask_accum is not None and t_mask is not None:
            mask_accum[:, :, y0:y1, x0:x1] += t_mask * w2d
            saw_mask = True
        weight_sum[:, :, y0:y1, x0:x1] += w2d

    norm = weight_sum.clamp_min(1e-6)
    flows_out = (flow_accum / norm).cpu()
    masks_out = (mask_accum / norm)[:, 0].cpu() if (mask_accum is not None and saw_mask) else None
    return flows_out, masks_out


def render_flow_video(
    model: BaseFrameGenerator,
    input_video: str | Path,
    out_flow_path: str | Path,
    *,
    out_mask_path: str | Path | None = None,
    device: torch.device | str | None = None,
    amp_dtype: torch.dtype | str = "bf16",
    max_flow: float | None = 20.0,
    sync_4x: bool = True,
    crf: int = 18,
    codec: str = "libx264",
    output_fps: float | None = None,
    tile_size: int | str | None = "auto",
    tile_overlap: int = 64,
    scene_threshold: float | None = 0.35,
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> tuple[Path, Path | None]:
    """Render t->0 HSV optical flow (and optional occlusion mask) for flow-capable models (IFNet)."""
    if not getattr(model, "supports_flow", False):
        raise ValueError(
            f"Model architecture {type(model).__name__} does not expose optical flow tensors"
        )
    parsed_tile = parse_tile_size(tile_size) if tile_size is not None else None
    if tile_overlap < 0:
        raise ValueError(f"tile_overlap must be non-negative; got {tile_overlap}")
    tile_limit = 768 if parsed_tile == "auto" else parsed_tile
    if isinstance(tile_limit, int) and tile_overlap >= tile_limit:
        raise ValueError(
            f"tile_overlap ({tile_overlap}) must be strictly less than tile_size ({tile_limit})"
        )

    orig_device = get_model_device(model)
    was_training = model.training
    dev = resolve_device(device)
    moved = dev != orig_device
    if moved:
        model = model.to(dev)
    model.eval()
    dtype = resolve_amp_dtype(amp_dtype, dev)

    try:
        with contextlib.ExitStack() as stack:
            reader = stack.enter_context(VideoFrameReader(input_video, as_float=True))
            meta = reader.meta
            total_intervals = estimate_total_intervals(meta)
            intervals_done = 0
            if progress_callback is not None:
                progress_callback(0, total_intervals)
            fps_out = (
                float(output_fps)
                if output_fps is not None and float(output_fps) > 0.0
                else float(meta.fps)
            )
            flow_writer: VideoFrameWriter | None = None
            mask_writer: VideoFrameWriter | None = None

            def _ensure_writers() -> tuple[VideoFrameWriter, VideoFrameWriter | None]:
                nonlocal flow_writer, mask_writer
                if flow_writer is None:
                    flow_writer = stack.enter_context(
                        VideoFrameWriter(
                            out_flow_path,
                            width=meta.width,
                            height=meta.height,
                            fps=fps_out,
                            codec=codec,
                            crf=crf,
                        )
                    )
                if out_mask_path is not None and mask_writer is None:
                    mask_writer = stack.enter_context(
                        VideoFrameWriter(
                            out_mask_path,
                            width=meta.width,
                            height=meta.height,
                            fps=fps_out,
                            codec=codec,
                            crf=crf,
                        )
                    )
                return flow_writer, mask_writer

            black = np.zeros((meta.height, meta.width, 3), dtype=np.uint8)
            neutral_mask = np.full((meta.height, meta.width, 3), fill_value=128, dtype=np.uint8)
            n_slots = 3 if sync_4x else 1

            with torch.inference_mode():
                for _anchor, interval_anchors in iter_context_windows(
                    reader,
                    context_frames=model.context_frames,
                    scene_threshold=scene_threshold,
                ):
                    if interval_anchors is None:
                        if sync_4x or flow_writer is None:
                            fw, mw = _ensure_writers()
                            fw.write_frame(black)
                            if mw is not None:
                                mw.write_frame(neutral_mask)
                        continue

                    f0, f1 = extract_central_pair(interval_anchors.unsqueeze(0))
                    if is_scene_cut(f0[0], f1[0], threshold=scene_threshold):
                        fw, mw = _ensure_writers()
                        _write_interval_frames(fw, [black] * n_slots, sync_4x=sync_4x)
                        if mw is not None:
                            _write_interval_frames(mw, [neutral_mask] * n_slots, sync_4x=sync_4x)
                        intervals_done += 1
                        if progress_callback is not None:
                            total = (
                                max(total_intervals, intervals_done)
                                if total_intervals is not None
                                else None
                            )
                            progress_callback(intervals_done, total)
                        continue

                    flows, masks = _predict_flows_and_masks(
                        model,
                        interval_anchors,
                        dev=dev,
                        dtype=dtype,
                        sync_4x=sync_4x,
                        need_mask=out_mask_path is not None,
                        tile_size=parsed_tile,
                        tile_overlap=tile_overlap,
                    )

                    fw, mw = _ensure_writers()
                    flow_rgb_list = [
                        flow_to_rgb(flows[t], max_flow=max_flow) for t in range(flows.shape[0])
                    ]
                    _write_interval_frames(fw, flow_rgb_list, sync_4x=sync_4x)

                    if mw is not None:
                        if masks is not None:
                            mask_rgb_list = [
                                np.repeat(
                                    np.rint(masks[t].numpy() * 255.0)
                                    .clip(0, 255)
                                    .astype(np.uint8)[..., None],
                                    3,
                                    axis=2,
                                )
                                for t in range(masks.shape[0])
                            ]
                        else:
                            mask_rgb_list = [neutral_mask] * len(flow_rgb_list)
                        _write_interval_frames(mw, mask_rgb_list, sync_4x=sync_4x)

                    intervals_done += 1
                    if progress_callback is not None:
                        total = (
                            max(total_intervals, intervals_done)
                            if total_intervals is not None
                            else None
                        )
                        progress_callback(intervals_done, total)
    finally:
        if was_training:
            model.train()
        if moved:
            model.to(orig_device)

    if progress_callback is not None:
        final_count = max(1, intervals_done)
        progress_callback(final_count, final_count)
    return Path(out_flow_path), (Path(out_mask_path) if out_mask_path is not None else None)


_CSV_COLUMNS: tuple[str, ...] = (
    "arch",
    "context_frames",
    "params_m",
    "gmacs",
    "psnr",
    "ssim",
    "lpips",
    "temporal_flicker",
    "output_fps_4x",
    "latency_ms_per_interval",
    "peak_vram_mb",
    "checkpoint_path",
)


def write_benchmark_reports(
    results: Sequence[EvalMetrics | dict[str, Any]],
    out_dir: str | Path,
) -> tuple[Path, Path, Path]:
    """Write benchmark_summary.{csv,md} and quality_vs_latency.png Pareto chart."""
    if not results:
        raise ValueError("results sequence must not be empty")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = [
        r.to_dict() if isinstance(r, EvalMetrics) else dict(r) for r in results
    ]

    csv_path = out_root / "benchmark_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    md_path = out_root / "benchmark_summary.md"
    md_lines = [
        "# Deep Frame Generation (dfg) Benchmark Summary",
        "",
        "| Arch | Context `K` | Params (M) | GMACs | PSNR (dB) | SSIM | LPIPS | Flicker | 4x Output FPS | Latency (ms) | Peak VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        gmacs_val = float(r["gmacs"])
        gmacs_str = f"{gmacs_val:.2f}" if gmacs_val > 0.0 else "N/A"
        md_lines.append(
            "| {arch} | {k} | {pm:.2f} | {gm} | {psnr:.3f} | {ssim:.4f} | {lpips:.4f} | "
            "{flicker:.5f} | {fps:.1f} | {lat:.2f} | {vram:.1f} |".format(
                arch=r["arch"],
                k=r["context_frames"],
                pm=float(r["params_m"]),
                gm=gmacs_str,
                psnr=float(r["psnr"]),
                ssim=float(r["ssim"]),
                lpips=float(r["lpips"]),
                flicker=float(r["temporal_flicker"]),
                fps=float(r["output_fps_4x"]),
                lat=float(r["latency_ms_per_interval"]),
                vram=float(r["peak_vram_mb"]),
            )
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    chart_path = out_root / "quality_vs_latency.png"
    render_pareto_chart(rows, chart_path)
    return csv_path, md_path, chart_path


_MODEL_STYLE: dict[str, dict[str, Any]] = {
    "ifnet": {"label": "IFNet", "color": "#16a34a", "marker": "^", "linestyle": "-"},
    "ifnet_k2": {"label": "IFNet", "color": "#d97706", "marker": "v", "linestyle": "-."},
    "flavr": {"label": "FLAVR", "color": "#2563eb", "marker": "s", "linestyle": "-"},
    "emavfi": {"label": "EMA-VFI", "color": "#dc2626", "marker": "o", "linestyle": "-"},
    "film": {"label": "FILM (Pretrained)", "color": "#7c3aed", "marker": "D", "linestyle": "--"},
}


def _arch_style(arch: str) -> dict[str, Any]:
    low = arch.lower()
    if low in _MODEL_STYLE:
        return _MODEL_STYLE[low]
    key = low.split("_")[0]
    return _MODEL_STYLE.get(
        key, {"label": arch, "color": "#475569", "marker": "o", "linestyle": "-"}
    )


def render_pareto_chart(
    rows: Sequence[EvalMetrics | dict[str, Any]],
    chart_path: str | Path,
    *,
    title_suffix: str = "",
    dpi: int = 300,
) -> Path:
    """Plot PSNR vs 4x FPS and LPIPS vs 4x FPS Pareto charts."""
    norm_rows = [r.to_dict() if isinstance(r, EvalMetrics) else dict(r) for r in rows]
    out = Path(chart_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(12.0, 5.0), dpi=dpi)
    FigureCanvasAgg(fig)
    ax_psnr, ax_lpips = fig.subplots(1, 2)

    markers_by_k = {2: "o", 4: "^"}
    fps_vals = [float(r["output_fps_4x"]) for r in norm_rows]
    max_fps = max(fps_vals) if fps_vals else 1.0

    for idx, row in enumerate(norm_rows):
        arch = str(row["arch"])
        k_val = int(row["context_frames"])
        fps = float(row["output_fps_4x"])
        psnr = float(row["psnr"])
        lpips_val = float(row["lpips"])
        style = _arch_style(f"{arch}_k{k_val}")
        color = style["color"]
        marker = "D" if arch.lower() == "film" else markers_by_k.get(k_val, "s")
        disp_name = style["label"]
        label = (
            f"{disp_name}\n({row.get('params_m', 0):.1f}M)"
            if arch.lower() == "film"
            else f"{disp_name} (K={k_val})"
        )

        near_right = fps > max_fps * 0.78 and len(norm_rows) > 1
        ha = "right" if near_right else "left"
        dx = -8 if near_right else 8
        dy_psnr = 7 if idx % 2 == 0 else -14
        dy_lpips = -14 if idx % 2 == 0 else 7

        ax_psnr.scatter(
            fps,
            psnr,
            color=color,
            marker=marker,
            s=115,
            edgecolors="black",
            linewidths=0.8,
            zorder=4,
        )
        ax_psnr.annotate(
            label,
            (fps, psnr),
            xytext=(dx, dy_psnr),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            ha=ha,
        )

        ax_lpips.scatter(
            fps,
            lpips_val,
            color=color,
            marker=marker,
            s=115,
            edgecolors="black",
            linewidths=0.8,
            zorder=4,
        )
        ax_lpips.annotate(
            label,
            (fps, lpips_val),
            xytext=(dx, dy_lpips),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            ha=ha,
        )

    ax_psnr.set_title("Reconstruction Quality (PSNR) vs. Speed", fontsize=11, fontweight="bold")
    ax_psnr.set_xlabel("4x Slow-Mo Output FPS (higher is faster)", fontsize=9.5)
    ax_psnr.set_ylabel("PSNR (dB, higher is better)", fontsize=9.5)
    ax_psnr.margins(x=0.18, y=0.18)
    ax_psnr.grid(True, linestyle="--", alpha=0.35)

    ax_lpips.set_title("Perceptual Distance (LPIPS) vs. Speed", fontsize=11, fontweight="bold")
    ax_lpips.set_xlabel("4x Slow-Mo Output FPS (higher is faster)", fontsize=9.5)
    ax_lpips.set_ylabel("LPIPS (lower is better)", fontsize=9.5)
    ax_lpips.margins(x=0.18, y=0.18)
    ax_lpips.grid(True, linestyle="--", alpha=0.35)

    if title_suffix:
        fig.suptitle(
            f"Quality–Speed Pareto Frontier — {title_suffix}",
            fontsize=12.5,
            fontweight="bold",
            y=1.03,
        )
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out


def render_stride_degradation_chart(
    results_by_model: dict[str, dict[int, dict[str, float]]],
    out_path: str | Path,
    *,
    title_suffix: str = "Adobe240 Test Set (20 Unseen Clips)",
    dpi: int = 300,
) -> Path:
    """Plot PSNR and LPIPS degradation across increasing temporal strides (motion magnitude)."""
    if not results_by_model:
        raise ValueError("results_by_model must not be empty")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    all_strides = sorted({int(s) for m in results_by_model.values() for s in m})
    stride_labels = {
        4: "Stride 4\n(60→240 FPS)",
        8: "Stride 8\n(30→120 FPS)",
        12: "Stride 12\n(20→80 FPS)",
        16: "Stride 16\n(15→60 FPS)",
    }
    x_pos = np.arange(len(all_strides), dtype=np.float64)

    fig = Figure(figsize=(12.2, 5.1), dpi=dpi)
    FigureCanvasAgg(fig)
    ax_psnr, ax_lpips = fig.subplots(1, 2)

    for model_key, stride_map in results_by_model.items():
        style = _arch_style(model_key)
        xs = [i for i, s in enumerate(all_strides) if s in stride_map]
        psnrs = [float(stride_map[all_strides[i]]["psnr"]) for i in xs]
        lpips_vals = [float(stride_map[all_strides[i]]["lpips"]) for i in xs]

        label = style["label"]
        if "_k2" in model_key.lower():
            label = f"{label} (K=2)"
        elif "_k4" in model_key.lower():
            label = f"{label} (K=4)"

        ax_psnr.plot(
            xs,
            psnrs,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.3,
            markersize=7.5,
            label=label,
        )
        ax_lpips.plot(
            xs,
            lpips_vals,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.3,
            markersize=7.5,
            label=label,
        )

    for ax, ylabel, title in (
        (ax_psnr, "PSNR (dB, higher is better)", "PSNR vs. Motion Magnitude"),
        (ax_lpips, "LPIPS (VGG, lower is better)", "Perceptual Error (LPIPS) vs. Motion Magnitude"),
    ):
        ax.set_xticks(x_pos)
        ax.set_xticklabels([stride_labels.get(s, f"Stride {s}") for s in all_strides], fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.margins(x=0.12, y=0.12)

    handles, labels = ax_psnr.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=min(5, len(labels)),
        frameon=True,
        fontsize=9.5,
    )
    if title_suffix:
        fig.suptitle(title_suffix, y=1.08, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out


def render_training_curves_chart(
    histories_by_model: dict[str, Sequence[dict[str, Any]]],
    out_path: str | Path,
    *,
    dpi: int = 300,
) -> Path:
    """Plot validation PSNR and LPIPS convergence curves across training epochs."""
    if not histories_by_model:
        raise ValueError("histories_by_model must not be empty")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(12.0, 4.8), dpi=dpi)
    FigureCanvasAgg(fig)
    ax_psnr, ax_lpips = fig.subplots(1, 2)

    for model_key, history in histories_by_model.items():
        if not history:
            continue
        style = _arch_style(model_key)
        epochs = [int(round(float(row["epoch"]))) for row in history]
        psnrs = [float(row["val/psnr"]) for row in history if "val/psnr" in row]
        lpips_vals = [float(row["val/lpips"]) for row in history if "val/lpips" in row]
        label = style["label"]
        if "_k2" in model_key.lower():
            label = f"{label} (K=2)"
        elif "_k4" in model_key.lower():
            label = f"{label} (K=4)"

        if len(psnrs) == len(epochs):
            ax_psnr.plot(
                epochs,
                psnrs,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.1,
                markersize=5.5,
                label=f"{label} (best {max(psnrs):.2f} dB)",
            )
        if len(lpips_vals) == len(epochs):
            ax_lpips.plot(
                epochs,
                lpips_vals,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.1,
                markersize=5.5,
                label=f"{label} (best {min(lpips_vals):.4f})",
            )

    ax_psnr.set_title("Validation PSNR Convergence (Adobe240 Val)", fontsize=11, fontweight="bold")
    ax_psnr.set_xlabel("Epoch", fontsize=10)
    ax_psnr.set_ylabel("Validation PSNR (dB ↑)", fontsize=10)
    ax_psnr.grid(True, linestyle="--", alpha=0.35)
    ax_psnr.legend(loc="lower right", fontsize=8.5)

    ax_lpips.set_title(
        "Validation LPIPS Convergence (Adobe240 Val)", fontsize=11, fontweight="bold"
    )
    ax_lpips.set_xlabel("Epoch", fontsize=10)
    ax_lpips.set_ylabel("Validation LPIPS (VGG ↓)", fontsize=10)
    ax_lpips.grid(True, linestyle="--", alpha=0.35)
    ax_lpips.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out


def render_per_clip_comparison_chart(
    per_clip_by_model: dict[str, dict[str, dict[str, float]]],
    out_path: str | Path,
    *,
    metric: str = "psnr",
    title: str = "Per-Clip PSNR Across 20 Unseen Adobe240 Test Clips (Stride 8, 30→120 FPS)",
    dpi: int = 300,
) -> Path:
    """Plot per-clip metric distribution across all test clips sorted from hardest to easiest."""
    if not per_clip_by_model:
        raise ValueError("per_clip_by_model must not be empty")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    common_clips = sorted(
        set.intersection(*(set(clip_map.keys()) for clip_map in per_clip_by_model.values()))
    )
    if not common_clips:
        raise ValueError("No overlapping clip_ids found across models")

    # Sort from hardest (lowest PSNR / highest LPIPS) to easiest.
    reverse = metric.lower() == "lpips"
    sorted_clips = sorted(
        common_clips,
        key=lambda cid: float(np.mean([float(m[cid][metric]) for m in per_clip_by_model.values()])),
        reverse=reverse,
    )
    short_names = [cid.split("/")[-1] for cid in sorted_clips]
    xs = np.arange(len(sorted_clips), dtype=np.float64)

    fig = Figure(figsize=(13.5, 5.2), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.subplots(1, 1)

    for model_key, clip_map in per_clip_by_model.items():
        style = _arch_style(model_key)
        vals = [float(clip_map[cid][metric]) for cid in sorted_clips]
        mean_val = float(np.mean(vals))
        label = style["label"]
        if "_k2" in model_key.lower():
            label = f"{label} (K=2)"
        elif "_k4" in model_key.lower():
            label = f"{label} (K=4)"
        ax.plot(
            xs,
            vals,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.0,
            markersize=6.0,
            label=f"{label} (mean {mean_val:.2f})"
            if metric == "psnr"
            else f"{label} (mean {mean_val:.4f})",
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(short_names, rotation=42, ha="right", fontsize=8.5)
    ax.set_xlabel("Unseen Adobe240 Test Clips (Sorted Hardest → Easiest)", fontsize=10)
    ylabel = "PSNR (dB, higher is better)" if metric == "psnr" else f"{metric.upper()}"
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left" if metric == "psnr" else "upper right", ncol=2, fontsize=9)

    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out


def render_qualitative_comparison_figure(
    cases: Sequence[dict[str, Any]],
    out_path: str | Path,
    *,
    amplify_error: float = 5.0,
    dpi: int = 220,
) -> Path:
    """Render multi-case zoomed crops, amplified error heatmaps, and optional IFNet HSV flow.

    Each item in `cases` must contain:
      - `title`: str
      - `full_gt`: uint8/float RGB full frame (H, W, 3)
      - `roi`: `(y0, y1, x0, x1)` crop box highlighted on `full_gt`
      - `gt_crop`: uint8/float RGB crop (h, w, 3)
      - `preds`: dict[str, tuple[np.ndarray, float]] mapping model label -> (pred_crop, psnr_db)
      - `flow_crop`: optional uint8 RGB HSV flow crop (h, w, 3)
    """
    if not cases:
        raise ValueError("cases must not be empty")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    model_labels = list(cases[0]["preds"].keys())
    n_cols = 2 + len(model_labels)
    n_rows = len(cases) * 2

    fig = Figure(figsize=(2.65 * n_cols, 2.35 * n_rows), dpi=dpi)
    FigureCanvasAgg(fig)
    axes = fig.subplots(n_rows, n_cols, squeeze=False)

    for c_idx, case in enumerate(cases):
        row_rgb = c_idx * 2
        row_err = c_idx * 2 + 1

        full_u8 = np.rint(_to_hwc_float01(case["full_gt"]) * 255.0).clip(0, 255).astype(np.uint8)
        y0, y1, x0, x1 = case["roi"]
        full_boxed = full_u8.copy()
        cv2.rectangle(
            full_boxed, (x0, y0), (x1, y1), (239, 68, 68), thickness=max(3, full_u8.shape[1] // 220)
        )

        gt_crop_u8 = np.rint(_to_hwc_float01(case["gt_crop"]) * 255.0).clip(0, 255).astype(np.uint8)

        # Row A: Full frame + ROI, GT crop, Model crops
        axes[row_rgb, 0].imshow(full_boxed)
        axes[row_rgb, 0].set_title(case["title"], fontsize=8.5, fontweight="bold")
        axes[row_rgb, 1].imshow(gt_crop_u8)
        axes[row_rgb, 1].set_title("Ground Truth Crop", fontsize=8.5, fontweight="bold")

        # Row B col 0: IFNet HSV flow crop (or blank legend)
        flow_crop = case.get("flow_crop")
        if flow_crop is not None:
            axes[row_err, 0].imshow(flow_crop)
            axes[row_err, 0].set_title("IFNet Flow (t→0 HSV)", fontsize=8.5)
        else:
            axes[row_err, 0].axis("off")

        axes[row_err, 1].imshow(np.zeros_like(gt_crop_u8))
        axes[row_err, 1].text(
            0.5,
            0.5,
            f"|Pred - GT| × {amplify_error:g}\n(Darker = Lower Error)",
            color="white",
            ha="center",
            va="center",
            fontsize=8,
            transform=axes[row_err, 1].transAxes,
        )
        axes[row_err, 1].set_title("Residual Error Scale", fontsize=8.5)

        for m_idx, m_label in enumerate(model_labels):
            pred_crop, psnr_db = case["preds"][m_label]
            pred_u8 = np.rint(_to_hwc_float01(pred_crop) * 255.0).clip(0, 255).astype(np.uint8)
            err_u8 = render_error_heatmap(pred_u8, gt_crop_u8, amplify=amplify_error)

            axes[row_rgb, 2 + m_idx].imshow(pred_u8)
            axes[row_rgb, 2 + m_idx].set_title(
                f"{m_label} ({psnr_db:.2f} dB)", fontsize=8.5, fontweight="bold"
            )
            axes[row_err, 2 + m_idx].imshow(err_u8)
            axes[row_err, 2 + m_idx].set_title(f"{m_label} Error", fontsize=8.0)

        for r in (row_rgb, row_err):
            for col in range(n_cols):
                axes[r, col].set_xticks([])
                axes[r, col].set_yticks([])

    fig.tight_layout(h_pad=0.6, w_pad=0.35)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out
