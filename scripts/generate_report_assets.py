"""Unified capstone benchmark and publication-ready figure generator for dfg.

Evaluates FLAVR, EMA-VFI, IFNet (plus IFNet K=2 when present) and pretrained Google FILM
on clip-balanced unseen Adobe240 test windows across Strides 4, 8, and 12 with 720p HD
hardware profiling, then exports CSV/Markdown/JSON tables and 300-DPI figures.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from dfg.data.dataset import HighFPSSequenceDataset
from dfg.engine.inferencer import (
    autocast_context,
    load_model_from_checkpoint,
    release_model,
    resolve_amp_dtype,
    resolve_device,
    suppress_static_background_bleed,
)
from dfg.eval import (
    EvalMetrics,
    ModelProfile,
    compute_psnr,
    evaluate_checkpoint,
    flow_to_rgb,
    profile_model,
    render_error_heatmap,
    render_pareto_chart,
    render_per_clip_comparison_chart,
    render_qualitative_comparison_figure,
    render_stride_degradation_chart,
    render_training_curves_chart,
)
from dfg.models.base import pad_to_multiple, unpad
from dfg.video.ffmpeg_io import VideoFrameReader

DEFAULT_MANIFEST = Path("data/adobe240/manifest.json")
DEFAULT_OUT_DIR = Path("results/capstone_report")
DEFAULT_STRIDES = (4, 8, 12)
DEFAULT_PROFILE_HW = (720, 1280)


def _discover_benchmark_targets() -> list[tuple[str, str]]:
    """Return ordered `(model_key, checkpoint_spec)` pairs available for benchmarking."""
    candidates: list[tuple[str, Path]] = [
        ("ifnet_k4", Path("runs/ifnet_k4_multistride/best_psnr.pt")),
        ("flavr_k4", Path("runs/flavr_k4_multistride/best_psnr.pt")),
        ("emavfi_k4", Path("runs/emavfi_k4_multistride/best_psnr.pt")),
        ("ifnet_k2", Path("runs/ifnet_k2_multistride/best_psnr.pt")),
    ]
    targets: list[tuple[str, str]] = [
        (key, str(path)) for key, path in candidates if path.is_file()
    ]
    targets.append(("film", "film"))
    return targets


def _display_name(model_key: str) -> str:
    mapping = {
        "ifnet_k4": "IFNet (K=4)",
        "flavr_k4": "FLAVR (K=4)",
        "emavfi_k4": "EMA-VFI (K=4)",
        "ifnet_k2": "IFNet (K=2)",
        "film": "FILM (Pretrained)",
    }
    return mapping.get(model_key, model_key)


def _format_gmacs(val: float) -> str:
    return f"{val:.1f}" if val > 0.0 else "N/A"


def _write_master_tables(
    payload: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write combined multi-stride CSV and Markdown summary tables."""
    models: dict[str, Any] = payload["models"]
    strides: list[int] = [int(s) for s in payload["strides"]]
    prof_hw = payload["profile_hw"]

    csv_path = out_dir / "master_benchmark.csv"
    fieldnames = [
        "model_key",
        "arch",
        "context_frames",
        "stride",
        "num_samples",
        "num_frames_evaluated",
        "psnr",
        "ssim",
        "lpips",
        "temporal_flicker",
        "params_m",
        "gmacs",
        "latency_ms_per_interval",
        "output_fps_4x",
        "peak_vram_mb",
        "profile_height",
        "profile_width",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model_key, entry in models.items():
            for s in strides:
                row = entry["by_stride"][str(s)]
                writer.writerow(
                    {
                        "model_key": model_key,
                        "stride": s,
                        **{k: row[k] for k in fieldnames if k not in {"model_key", "stride"}},
                    }
                )

    md_lines = [
        "# Deep Frame Generation (`dfg`) — Unified Capstone Benchmark",
        "",
        f"- **Dataset**: `{payload['manifest_path']}` (`test` split, `{payload['samples_per_clip']}` evenly-spaced windows per clip across all 20 unseen clips = `200` intervals / `600` interpolated frames per stride)",
        f"- **Hardware Profile Resolution**: `{prof_hw[0]}×{prof_hw[1]}` (720p HD, `bf16` for `dfg` models, native `fp16` for TorchScript `FILM`)",
        "",
        "## 1. Quality Across Motion Regimes (Strides 4 / 8 / 12)",
        "",
        "| Model | Params (M) | Stride 4 (60→240 FPS)<br>PSNR ↑ / SSIM ↑ / LPIPS ↓ / Flicker ↓ | Stride 8 (30→120 FPS)<br>PSNR ↑ / SSIM ↑ / LPIPS ↓ / Flicker ↓ | Stride 12 (20→80 FPS)<br>PSNR ↑ / SSIM ↑ / LPIPS ↓ / Flicker ↓ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for model_key, entry in models.items():
        prof = entry["profile"]
        cells: list[str] = []
        for s in strides:
            r = entry["by_stride"][str(s)]
            cells.append(
                f"{r['psnr']:.2f} / {r['ssim']:.4f} / {r['lpips']:.4f} / {r['temporal_flicker']:.4f}"
            )
        md_lines.append(
            f"| **{_display_name(model_key)}** | `{prof['params_m']:.2f}` | "
            + " | ".join(cells)
            + " |"
        )

    md_lines.extend(
        [
            "",
            f"## 2. Efficiency Profile at {prof_hw[0]}×{prof_hw[1]} (720p HD, RTX 4080 12 GB)",
            "",
            "| Model | Context `K` | Params (M) | GMACs (720p) | Latency / Interval (ms) ↓ | 4x Output FPS ↑ | Peak VRAM (MB) ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for model_key, entry in models.items():
        prof = entry["profile"]
        md_lines.append(
            f"| **{_display_name(model_key)}** | `{prof['context_frames']}` | "
            f"`{prof['params_m']:.2f}` | `{_format_gmacs(float(prof['gmacs']))}` | "
            f"`{prof['latency_ms_per_interval']:.2f}` | `{prof['output_fps_4x']:.1f}` | "
            f"`{prof['peak_vram_mb']:.1f}` |"
        )

    md_path = out_dir / "master_benchmark.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _find_highest_motion_roi(
    i0: np.ndarray,
    i1: np.ndarray,
    *,
    crop_size: int = 240,
) -> tuple[int, int, int, int]:
    """Locate the (y0, y1, x0, x1) crop with peak inter-frame motion energy."""
    h, w = i0.shape[:2]
    cs = min(crop_size, h, w)
    diff = np.abs(i1.astype(np.float32) - i0.astype(np.float32)).mean(axis=-1)
    # Use integral image for exact fast box-sum maximum.
    integ = cv2.integral(diff)
    box_sum = integ[cs:, cs:] - integ[:-cs, cs:] - integ[cs:, :-cs] + integ[:-cs, :-cs]
    best_y, best_x = np.unravel_index(int(np.argmax(box_sum)), box_sum.shape)
    return int(best_y), int(best_y + cs), int(best_x), int(best_x + cs)


def _generate_qualitative_adobe240_figure(
    targets: list[tuple[str, str]],
    per_clip_stride8: dict[str, dict[str, dict[str, float]]],
    manifest_path: Path,
    out_path: Path,
    *,
    device: torch.device,
) -> Path:
    """Pick 3 diverse test clips (hardest, median, sharp-detail) at Stride 8 and render crops."""
    ifnet_clips = per_clip_stride8.get("ifnet_k4", next(iter(per_clip_stride8.values())))
    ranked_clips = sorted(ifnet_clips.items(), key=lambda kv: float(kv[1]["psnr"]))
    n_clips = len(ranked_clips)
    chosen_ids = [
        ranked_clips[1][0] if n_clips > 2 else ranked_clips[0][0],  # Hard fast-motion clip
        ranked_clips[n_clips // 2][0],  # Median difficulty clip
        ranked_clips[max(0, (3 * n_clips) // 4)][0],  # High-detail texture clip
    ]
    # Deduplicate while preserving order
    chosen_ids = list(dict.fromkeys(chosen_ids))

    ds_k4 = HighFPSSequenceDataset(
        manifest_path=manifest_path,
        split="test",
        context_frames=4,
        temporal_stride=8,
        patch_size=None,
        augment=False,
        align_bounds_to_k4=True,
    )
    clip_sample_idx: dict[str, int] = {}
    by_clip: dict[str, list[int]] = {}
    for idx, sample in enumerate(ds_k4.samples):
        if sample.clip_id in chosen_ids:
            by_clip.setdefault(sample.clip_id, []).append(idx)
    for cid in chosen_ids:
        idxs = by_clip[cid]
        clip_sample_idx[cid] = idxs[len(idxs) // 2]

    # Preload sample tensors once
    sample_data: dict[str, dict[str, Any]] = {}
    for cid in chosen_ids:
        item = ds_k4[clip_sample_idx[cid]]
        anchors = item["anchors"]  # (4, 3, H, W)
        gt_mid = item["targets"][1]  # t=0.50 frame, (3, H, W)
        i0_np = anchors[1].permute(1, 2, 0).numpy()
        i1_np = anchors[2].permute(1, 2, 0).numpy()
        gt_np = gt_mid.permute(1, 2, 0).numpy()
        roi = _find_highest_motion_roi(i0_np, i1_np, crop_size=240)
        y0, y1, x0, x1 = roi
        sample_data[cid] = {
            "anchors": anchors,
            "gt_mid": gt_mid,
            "full_gt": gt_np,
            "roi": roi,
            "gt_crop": gt_np[y0:y1, x0:x1],
            "preds": {},
            "flow_crop": None,
        }

    # Evaluate each model on the 3 selected frames
    for model_key, ckpt_spec in targets:
        if model_key == "ifnet_k2":
            continue  # Keep main visual grid focused on 4 paradigms (FLAVR, EMA-VFI, IFNet, FILM)
        model = None
        try:
            model, cfg = load_model_from_checkpoint(ckpt_spec, device=device)
            dtype = resolve_amp_dtype(cfg.train.amp_dtype, device)
            label = _display_name(model_key)
            with torch.inference_mode():
                for cid in chosen_ids:
                    entry = sample_data[cid]
                    anc = entry["anchors"]
                    if cfg.model.context_frames == 2:
                        anc_in = anc[1:3].unsqueeze(0).to(device)
                    else:
                        anc_in = anc.unsqueeze(0).to(device)
                    padded, orig_hw = pad_to_multiple(anc_in, multiple=64)
                    with autocast_context(device, dtype):
                        out = model.predict_interval(padded)
                    pred_mid = unpad(out.frames, orig_hw)[0, 1].float().clamp(0.0, 1.0).cpu()
                    y0, y1, x0, x1 = entry["roi"]
                    pred_crop_t = pred_mid[:, y0:y1, x0:x1]
                    gt_crop_t = entry["gt_mid"][:, y0:y1, x0:x1]
                    crop_psnr = compute_psnr(pred_crop_t.unsqueeze(0), gt_crop_t.unsqueeze(0))
                    entry["preds"][label] = (
                        pred_crop_t.permute(1, 2, 0).numpy(),
                        float(crop_psnr),
                    )
                    if model_key == "ifnet_k4" and out.flows is not None:
                        flow_mid = unpad(out.flows, orig_hw)[0, 1, :2].float().cpu()
                        flow_crop = flow_mid[:, y0:y1, x0:x1]
                        entry["flow_crop"] = flow_to_rgb(flow_crop)
        finally:
            release_model(model)

    cases: list[dict[str, Any]] = []
    # Order columns consistently: FLAVR, EMA-VFI, IFNet, FILM
    preferred_order = ["FLAVR (K=4)", "EMA-VFI (K=4)", "IFNet (K=4)", "FILM (Pretrained)"]
    for rank_label, cid in zip(
        ("Hard Motion", "Median Motion", "Fine Detail"), chosen_ids, strict=False
    ):
        entry = sample_data[cid]
        ordered_preds = {k: entry["preds"][k] for k in preferred_order if k in entry["preds"]}
        for k, v in entry["preds"].items():
            if k not in ordered_preds:
                ordered_preds[k] = v
        short_cid = cid.split("/")[-1]
        cases.append(
            {
                "title": f"{short_cid}\n({rank_label}, s=8)",
                "full_gt": entry["full_gt"],
                "roi": entry["roi"],
                "gt_crop": entry["gt_crop"],
                "preds": ordered_preds,
                "flow_crop": entry["flow_crop"],
            }
        )

    return render_qualitative_comparison_figure(cases, out_path, amplify_error=5.0)


def _generate_static_gate_ablation(
    ifnet_ckpt: str,
    video_path: Path,
    out_path: Path,
    *,
    device: torch.device,
) -> Path | None:
    """Render side-by-side IFNet static-background anti-bleed gate ON vs OFF ablation."""
    if not video_path.is_file():
        return None

    frames: list[np.ndarray] = []
    with VideoFrameReader(video_path, as_float=True) as reader:
        for idx, frame in enumerate(reader):
            frames.append(frame)
            if idx >= 180:
                break
    if len(frames) < 6:
        return None

    model = None
    try:
        model, cfg = load_model_from_checkpoint(ifnet_ckpt, device=device)
        dtype = resolve_amp_dtype(cfg.train.amp_dtype, device)

        best_diff_score = -1.0
        best_bundle: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]] | None = (
            None
        )

        # Sample candidate intervals to find the clearest static-background anti-bleed effect.
        sample_indices = list(range(10, len(frames) - 3, 12))
        with torch.inference_mode():
            for idx in sample_indices:
                anc_np = np.stack(
                    [frames[idx - 1], frames[idx], frames[idx + 1], frames[idx + 2]], axis=0
                )
                anc_t = (
                    torch.from_numpy(np.transpose(anc_np, (0, 3, 1, 2)))
                    .unsqueeze(0)
                    .float()
                    .to(device)
                )
                padded, orig_hw = pad_to_multiple(anc_t, multiple=64)
                with autocast_context(device, dtype):
                    out = model.predict_interval(padded)
                pred_off = unpad(out.frames, orig_hw).float().clamp(0.0, 1.0)
                flows = unpad(out.flows, orig_hw).float() if out.flows is not None else None
                pred_on = suppress_static_background_bleed(anc_t, pred_off, flows=flows)

                # Measure max localized difference between Gate OFF and Gate ON at t=0.50
                off_mid = pred_off[0, 1].permute(1, 2, 0).cpu().numpy()
                on_mid = pred_on[0, 1].permute(1, 2, 0).cpu().numpy()
                diff = np.abs(off_mid - on_mid).mean(axis=-1)
                roi = _find_highest_motion_roi(off_mid, on_mid, crop_size=280)
                y0, y1, x0, x1 = roi
                score = float(diff[y0:y1, x0:x1].mean())
                if score > best_diff_score:
                    best_diff_score = score
                    best_bundle = (frames[idx], off_mid, on_mid, roi)

        if best_bundle is None:
            return None

        anchor_f, off_mid, on_mid, (y0, y1, x0, x1) = best_bundle
        full_u8 = np.rint(np.clip(anchor_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        cv2.rectangle(full_u8, (x0, y0), (x1, y1), (239, 68, 68), thickness=5)
        off_crop = off_mid[y0:y1, x0:x1]
        on_crop = on_mid[y0:y1, x0:x1]
        diff_heat = render_error_heatmap(off_crop, on_crop, amplify=10.0)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig = Figure(figsize=(12.5, 3.8), dpi=240)
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 4)

        panels = [
            (full_u8, "Input Anchor Frame + ROI"),
            (off_crop, "IFNet — Static Gate OFF"),
            (on_crop, "IFNet — Static Gate ON (Ours)"),
            (diff_heat, "Suppressed Bleed |OFF − ON| × 10"),
        ]
        for ax, (img, title) in zip(axes, panels, strict=True):
            ax.imshow(img)
            ax.set_title(title, fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(
            "Engineering Ablation: Shadow-Aware Static Background Anti-Bleed Gate (test_video.mp4)",
            fontsize=11,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=240, bbox_inches="tight")
        return out_path
    finally:
        release_model(model)


def _render_all_charts(payload: dict[str, Any], out_dir: Path) -> None:
    """Render Pareto, stride-degradation, training-curve, and per-clip charts from benchmark JSON."""
    models = payload["models"]
    prof_hw = payload["profile_hw"]

    # 1. Pareto chart at Stride 8 (realistic 30->120 FPS HD slow-mo) + Stride 4 reference
    for stride, fname, subtitle in (
        (
            8,
            "quality_vs_latency_720p.png",
            f"720p HD ({prof_hw[0]}×{prof_hw[1]}), Stride 8 (30→120 FPS)",
        ),
        (
            4,
            "quality_vs_latency_720p_s4.png",
            f"720p HD ({prof_hw[0]}×{prof_hw[1]}), Stride 4 (60→240 FPS)",
        ),
    ):
        rows = [
            entry["by_stride"][str(stride)]
            for entry in models.values()
            if str(stride) in entry["by_stride"]
        ]
        if rows:
            render_pareto_chart(rows, out_dir / fname, title_suffix=subtitle)

    # 2. Motion magnitude degradation chart (Stride 4 -> 8 -> 12)
    results_by_model: dict[str, dict[int, dict[str, float]]] = {}
    for model_key, entry in models.items():
        results_by_model[model_key] = {
            int(s): {"psnr": float(m["psnr"]), "lpips": float(m["lpips"])}
            for s, m in entry["by_stride"].items()
        }
    render_stride_degradation_chart(
        results_by_model,
        out_dir / "motion_stride_degradation.png",
        title_suffix="Quality Degradation Across Motion Speeds — Adobe240 Test (20 Unseen Clips)",
    )

    # 3. Training convergence curves from runs/*_multistride/train_summary.json
    histories: dict[str, list[dict[str, Any]]] = {}
    for model_key, run_dir in (
        ("ifnet_k4", Path("runs/ifnet_k4_multistride")),
        ("flavr_k4", Path("runs/flavr_k4_multistride")),
        ("emavfi_k4", Path("runs/emavfi_k4_multistride")),
        ("ifnet_k2", Path("runs/ifnet_k2_multistride")),
    ):
        summary_path = run_dir / "train_summary.json"
        if summary_path.is_file():
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            if data.get("history"):
                histories[model_key] = data["history"]
    if histories:
        render_training_curves_chart(histories, out_dir / "training_curves.png")

    # 4. Per-clip PSNR breakdown across all 20 test clips at Stride 8
    per_clip_s8: dict[str, dict[str, dict[str, float]]] = {}
    for model_key, entry in models.items():
        pc = entry.get("per_clip", {}).get("8")
        if pc:
            per_clip_s8[model_key] = pc
    if per_clip_s8:
        render_per_clip_comparison_chart(
            per_clip_s8,
            out_dir / "per_clip_psnr_20clips.png",
            metric="psnr",
            title="Per-Clip PSNR Across All 20 Unseen Adobe240 Test Clips (Stride 8, 30→120 FPS)",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified capstone benchmark & generate plots.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--samples-per-clip", type=int, default=10)
    parser.add_argument("--profile-h", type=int, default=DEFAULT_PROFILE_HW[0])
    parser.add_argument("--profile-w", type=int, default=DEFAULT_PROFILE_HW[1])
    parser.add_argument(
        "--charts-only", action="store_true", help="Re-render charts from cached JSON."
    )
    parser.add_argument("--skip-qualitative", action="store_true")
    parser.add_argument("--test-video", type=Path, default=Path("test_video.mp4"))
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "master_benchmark.json"
    device = resolve_device(None)
    targets = _discover_benchmark_targets()

    if args.charts_only:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "manifest_path": str(args.manifest),
            "split": "test",
            "samples_per_clip": args.samples_per_clip,
            "strides": list(DEFAULT_STRIDES),
            "profile_hw": [args.profile_h, args.profile_w],
            "models": {},
        }

        for model_key, ckpt_spec in targets:
            print(
                f"\n=== Profiling {_display_name(model_key)} at {args.profile_h}x{args.profile_w} ==="
            )
            model = None
            try:
                model, cfg = load_model_from_checkpoint(ckpt_spec, device=device)
                prof: ModelProfile = profile_model(
                    model,
                    hw=(args.profile_h, args.profile_w),
                    warmup=3,
                    iters=10,
                    device=device,
                    amp_dtype=cfg.train.amp_dtype,
                )
            finally:
                release_model(model)

            print(
                f"  params={prof.params_m:.2f}M, gmacs={_format_gmacs(prof.gmacs)}, "
                f"lat={prof.latency_ms_per_interval:.2f}ms, 4xFPS={prof.output_fps_4x:.1f}, "
                f"VRAM={prof.peak_vram_mb:.1f}MB"
            )

            model_entry: dict[str, Any] = {
                "checkpoint": ckpt_spec,
                "profile": asdict(prof),
                "by_stride": {},
                "per_clip": {},
            }

            for stride in DEFAULT_STRIDES:
                print(
                    f"  Evaluating {_display_name(model_key)} | stride={stride} "
                    f"({args.samples_per_clip} samples/clip)..."
                )
                per_clip: dict[str, dict[str, float]] = {}
                metrics: EvalMetrics = evaluate_checkpoint(
                    ckpt_spec,
                    manifest_path=args.manifest,
                    split="test",
                    temporal_stride=stride,
                    samples_per_clip=args.samples_per_clip,
                    lpips_net="vgg",
                    device=device,
                    profile_hw=(args.profile_h, args.profile_w),
                    per_clip_out=per_clip,
                    profile_override=prof,
                )
                model_entry["by_stride"][str(stride)] = metrics.to_dict()
                model_entry["per_clip"][str(stride)] = per_clip
                print(
                    f"    -> PSNR={metrics.psnr:.3f} dB | SSIM={metrics.ssim:.4f} | "
                    f"LPIPS={metrics.lpips:.4f} | Flicker={metrics.temporal_flicker:.5f}"
                )

            payload["models"][model_key] = model_entry
            # Persist incrementally so progress is never lost
            json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path, md_path = _write_master_tables(payload, out_dir)
    print(f"\nWrote tables: {csv_path}, {md_path}")
    _render_all_charts(payload, out_dir)
    print(f"Wrote quantitative charts to {out_dir}")

    if not args.skip_qualitative:
        per_clip_s8 = {
            k: v["per_clip"]["8"]
            for k, v in payload["models"].items()
            if "8" in v.get("per_clip", {})
        }
        if per_clip_s8:
            qual_path = _generate_qualitative_adobe240_figure(
                targets,
                per_clip_s8,
                args.manifest,
                out_dir / "qualitative_crops_adobe240.png",
                device=device,
            )
            print(f"Wrote qualitative crops figure: {qual_path}")

        ifnet_ckpt = dict(targets).get("ifnet_k4")
        if ifnet_ckpt is not None:
            gate_path = _generate_static_gate_ablation(
                ifnet_ckpt,
                args.test_video,
                out_dir / "static_gate_ablation.png",
                device=device,
            )
            if gate_path is not None:
                print(f"Wrote static-gate ablation figure: {gate_path}")


if __name__ == "__main__":
    main()
