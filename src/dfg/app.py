"""Interactive Gradio 6 studio for 4x slow-motion VFI and 3-architecture comparison."""

from __future__ import annotations

import atexit
import math
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch

from dfg.config import SUPPORTED_ARCHS, VALID_CONTEXT_FRAMES
from dfg.engine import (
    InterpolationResult,
    VideoSlowMoInferencer,
    discover_run_checkpoints,
    load_model_from_checkpoint,
    parse_tile_size,
    read_checkpoint_model_spec,
    release_model,
)
from dfg.engine.inferencer import resolve_amp_dtype, resolve_device
from dfg.eval import render_comparison_grid_video, render_flow_video
from dfg.models import (
    BaseFrameGenerator,
    build_model,
    count_parameters,
    is_film_alias,
    is_torchscript_archive,
)
from dfg.video import VideoFrameWriter

_ARCH_LABELS: dict[str, str] = {
    "flavr": "FLAVR (3D U-Net)",
    "ifnet": "IFNet (Optical Flow)",
    "emavfi": "EMA-VFI (Hybrid Transformer)",
    "film": "FILM (Large Motion Pyramid)",
}
_ARCH_SHORT_LABELS: dict[str, str] = {
    "flavr": "FLAVR",
    "ifnet": "IFNet",
    "emavfi": "EMA-VFI",
    "film": "FILM",
}
_TILE_CHOICES: list[str] = ["auto", "off", "512", "768"]
_NO_CHECKPOINT_LABEL = "(None — untrained demo weights)"
_GRADIO_PROGRESS = gr.Progress()
_SINGLE_TABLE_HEADERS: list[str] = ["Metric", "Value"]
_RACE_TABLE_HEADERS: list[str] = [
    "Architecture",
    "Context (K)",
    "Params (M)",
    "Weights",
    "In Frames",
    "Out Frames",
    "Out FPS",
    "Scene Cuts",
    "Tiles/Int",
    "Latency (s)",
    "Peak VRAM (MB)",
]


@dataclass(frozen=True)
class _SingleInferenceArtifact:
    """Internal result bundle shared between single-model mode and 3-arch race mode."""

    arch: str
    context_frames: int
    params: int
    weight_source: str
    result: InterpolationResult
    flow_path: Path | None
    mismatch_note: str | None = None


class DemoSessionManager:
    """Thread-safe bounded temporary workspace manager with per-session isolation."""

    def __init__(
        self,
        workspace_dir: str | Path | None = None,
        *,
        max_kept_runs: int = 4,
    ) -> None:
        if max_kept_runs < 1:
            raise ValueError(f"max_kept_runs must be >= 1, got {max_kept_runs}")
        self._lock = threading.Lock()
        self.owns_root = workspace_dir is None
        if workspace_dir is None:
            self.root_dir = Path(tempfile.mkdtemp(prefix="dfg_demo_")).resolve()
        else:
            self.root_dir = Path(workspace_dir).resolve()
            self.root_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir = self.root_dir / "samples"
        self.runs_dir = self.root_dir / "runs"
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

        self.max_kept_runs = int(max_kept_runs)
        self._run_dirs_by_session: dict[str, list[Path]] = {}
        self._counter = 0
        if self.owns_root:
            atexit.register(shutil.rmtree, str(self.root_dir), True)

    def new_sample_path(self, filename: str = "sample_motion.mp4") -> Path:
        """Allocate a deterministic or unique sample clip path outside the bounded run queue."""
        with self._lock:
            self._counter += 1
            sample_dir = self.samples_dir / f"clip_{self._counter:04d}"
            sample_dir.mkdir(parents=True, exist_ok=True)
            return sample_dir / filename

    def new_run_dir(self, prefix: str = "run", *, session_key: str = "default") -> Path:
        """Create a fresh run directory for `session_key` and prune stale dirs beyond limit."""
        safe_key = (
            "".join(ch for ch in session_key if ch.isalnum() or ch in {"_", "-"}) or "default"
        )
        with self._lock:
            self._counter += 1
            session_root = self.runs_dir / safe_key
            run_dir = session_root / f"{prefix}_{self._counter:04d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            queue = self._run_dirs_by_session.setdefault(safe_key, [])
            queue.append(run_dir)
            while len(queue) > self.max_kept_runs:
                stale = queue.pop(0)
                shutil.rmtree(stale, ignore_errors=True)
            return run_dir

    def close(self) -> None:
        """Clean up session workspace cleanly without holding dead references."""
        with self._lock:
            if self.owns_root:
                shutil.rmtree(self.root_dir, ignore_errors=True)
                self._run_dirs_by_session.clear()
                return
            for queue in self._run_dirs_by_session.values():
                for run_dir in queue:
                    shutil.rmtree(run_dir, ignore_errors=True)
            self._run_dirs_by_session.clear()
            shutil.rmtree(self.samples_dir, ignore_errors=True)


def create_demo_sample_video(
    out_path: str | Path,
    *,
    num_frames: int = 17,
    height: int = 192,
    width: int = 256,
    fps: float = 24.0,
) -> Path:
    """Generate a deterministic synthetic motion MP4 for quick UI demonstrations."""
    if num_frames < 5:
        raise ValueError(f"num_frames must be >= 5 for 4-frame context, got {num_frames}")
    if height <= 0 or width <= 0 or height % 2 != 0 or width % 2 != 0:
        raise ValueError(f"height and width must be positive even integers, got {(height, width)}")

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    yy, xx = np.mgrid[0:height, 0:width]
    grid = (((xx // 24) + (yy // 24)) % 2).astype(np.float32)
    base_bg = np.stack(
        [
            30 + 90 * (xx / max(width - 1, 1)) + 20 * grid,
            38 + 80 * (yy / max(height - 1, 1)) + 16 * grid,
            55 + 50 * (1.0 - xx / max(width - 1, 1)) + 24 * grid,
        ],
        axis=-1,
    )

    radius = max(12.0, min(height, width) * 0.11)
    box_half = max(10, min(height, width) // 10)

    with VideoFrameWriter(dst, width=width, height=height, fps=fps) as writer:
        for idx in range(num_frames):
            t = idx / max(num_frames - 1, 1)
            frame = base_bg.copy()

            cx = width * (0.2 + 0.6 * t)
            cy = height * (0.5 + 0.22 * np.sin(2.0 * np.pi * t))
            circle_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
            frame[circle_mask] = np.array([245.0, 105.0, 65.0], dtype=np.float32)

            bx = int(round(width * (0.78 - 0.56 * t)))
            by = int(round(height * (0.28 + 0.35 * t)))
            y0, y1 = max(0, by - box_half), min(height, by + box_half)
            x0, x1 = max(0, bx - box_half), min(width, bx + box_half)
            frame[y0:y1, x0:x1] = np.array([65.0, 220.0, 195.0], dtype=np.float32)

            writer.write_frame(np.clip(frame, 0, 255).astype(np.uint8))
    return dst


def _normalize_video_input(video_input: Any) -> Path:
    """Resolve uploaded video input from Gradio or Python caller and verify existence."""
    raw_path: str | Path | None = None
    if isinstance(video_input, (str, Path)):
        raw_path = video_input
    elif isinstance(video_input, dict):
        raw_path = video_input.get("path") or video_input.get("video")
    if raw_path is None or not str(raw_path).strip():
        raise gr.Error("Please upload a video or click 'Load Sample Clip' first.")
    path = Path(raw_path)
    if not path.is_file():
        raise gr.Error(f"Input video file does not exist: {path}")
    return path


def format_eta(seconds: float | None) -> str:
    """Format an estimated remaining duration in seconds into a compact human string."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0.0:
        return "estimating..."
    secs = int(round(seconds))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m"


class _StageProgressTracker:
    """Translate multi-stage step callbacks into Gradio progress updates with smoothed ETA."""

    def __init__(
        self,
        progress: Callable[..., Any] | None,
        *,
        min_interval_sec: float = 0.15,
    ) -> None:
        self._progress = progress
        self._min_interval_sec = float(min_interval_sec)
        self._run_start = time.perf_counter()
        self._last_emit = 0.0

    def emit(self, fraction: float, desc: str, *, force: bool = False) -> None:
        if self._progress is None:
            return
        now = time.perf_counter()
        clamped = max(0.0, min(1.0, float(fraction)))
        if not force and (now - self._last_emit) < self._min_interval_sec and 0.0 < clamped < 1.0:
            return
        self._last_emit = now
        self._progress(clamped, desc=desc)

    def make_stage_callback(
        self,
        label: str,
        *,
        unit: str = "intervals",
        start_frac: float = 0.0,
        end_frac: float = 1.0,
    ) -> Callable[[int, int | None], None]:
        stage_start = time.perf_counter()
        last_step_time = stage_start
        last_done = 0
        ema_step_sec: float | None = None
        span = max(1e-6, end_frac - start_frac)

        def _on_step(done: int, total: int | None) -> None:
            nonlocal last_step_time, last_done, ema_step_sec
            now = time.perf_counter()
            if done > last_done:
                dt_per_step = (now - last_step_time) / (done - last_done)
                # Step 1 often includes CUDA/kernel warmup; reset EMA once step >= 2 completes.
                if last_done <= 1 or ema_step_sec is None:
                    ema_step_sec = dt_per_step
                else:
                    ema_step_sec = 0.25 * dt_per_step + 0.75 * ema_step_sec
                last_step_time = now
                last_done = done

            if total is not None and total > 0:
                stage_frac = max(0.0, min(1.0, done / total))
                overall_frac = start_frac + span * stage_frac
                stage_eta = (
                    ema_step_sec * max(0, total - done)
                    if (ema_step_sec is not None and done > 0)
                    else None
                )
                if end_frac < 0.999 and overall_frac > 0.02 and done > 0:
                    elapsed_total = now - self._run_start
                    overall_eta = elapsed_total * (1.0 - overall_frac) / overall_frac
                    eta_text = (
                        f"Stage ETA: {format_eta(stage_eta)} · Total ETA: {format_eta(overall_eta)}"
                    )
                else:
                    eta_text = f"ETA: {format_eta(stage_eta)}"
                desc = f"{label}: {done}/{total} {unit} ({stage_frac * 100:.0f}%) — {eta_text}"
                force = done == 0 or done >= total
            else:
                overall_frac = start_frac
                desc = f"{label}: {done} {unit}..."
                force = done == 0
            self.emit(overall_frac, desc, force=force)

        return _on_step


def _resolve_model(
    arch: str,
    context_frames: int,
    checkpoint_path: str | Path | None,
    device: torch.device,
) -> tuple[BaseFrameGenerator, str, str, str | None]:
    """Load checkpoint weights when given, or fall back cleanly to initialized demo weights."""
    ckpt_text = str(checkpoint_path).strip() if checkpoint_path is not None else ""
    if ckpt_text == _NO_CHECKPOINT_LABEL:
        ckpt_text = ""
    if ckpt_text:
        ckpt = Path(ckpt_text)
        is_alias = is_film_alias(ckpt_text)
        if not is_alias and not ckpt.is_file():
            raise gr.Error(f"Checkpoint file not found: {ckpt}")
        try:
            model, cfg = load_model_from_checkpoint(ckpt_text if is_alias else ckpt, device=device)
        except Exception as exc:
            raise gr.Error(f"Failed to load checkpoint {ckpt_text}: {exc}") from exc
        resolved_arch = getattr(model, "arch", cfg.model.arch)
        mismatch_note: str | None = None
        if resolved_arch != arch or cfg.model.context_frames != int(context_frames):
            mismatch_note = (
                f"Loaded checkpoint overrides selection ({arch} K={context_frames}) "
                f"with saved config ({resolved_arch} K={cfg.model.context_frames})."
            )
        weight_label = ckpt_text if is_alias else ckpt.name
        return model.eval(), resolved_arch, f"checkpoint ({weight_label})", mismatch_note

    if arch not in SUPPORTED_ARCHS:
        raise gr.Error(f"Unsupported architecture {arch!r}; expected one of {SUPPORTED_ARCHS}.")
    k = int(context_frames)
    if k not in VALID_CONTEXT_FRAMES:
        raise gr.Error(f"context_frames must be one of {VALID_CONTEXT_FRAMES}, got {k}.")
    model = build_model(arch=arch, context_frames=k).to(device).eval()
    return model, arch, "untrained (demo fallback)", None


def _run_model_slowmo(
    *,
    input_video: Path,
    run_dir: Path,
    filename_prefix: str,
    arch: str,
    context_frames: int,
    checkpoint_path: str | Path | None,
    tile_mode: str | int | None,
    enable_scene_cut: bool,
    scene_threshold: float,
    slow_audio: bool,
    output_fps: float | None,
    render_flow: bool,
    device: torch.device,
    tracker: _StageProgressTracker | None = None,
    stage_start: float = 0.0,
    stage_end: float = 1.0,
    stage_prefix: str = "",
) -> _SingleInferenceArtifact:
    """Run one architecture end-to-end on `input_video` and release VRAM immediately after."""
    try:
        tile_size = parse_tile_size(tile_mode)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    threshold = float(scene_threshold) if enable_scene_cut else None
    fps_override = float(output_fps) if output_fps is not None and float(output_fps) > 0.0 else None
    amp_dtype = resolve_amp_dtype("bf16", device)

    model: BaseFrameGenerator | None = None
    try:
        if tracker is not None:
            loading_label = f"{stage_prefix}Loading {_ARCH_SHORT_LABELS.get(arch, arch)} model..."
            tracker.emit(stage_start, loading_label, force=True)
        model, resolved_arch, weight_source, mismatch_note = _resolve_model(
            arch, context_frames, checkpoint_path, device
        )
        params = count_parameters(model, trainable_only=False)
        resolved_k = model.context_frames
        out_video = run_dir / f"{filename_prefix}_{resolved_arch}_k{resolved_k}.mp4"
        flow_video = run_dir / f"flow_{resolved_arch}_k{resolved_k}.mp4"

        will_render_flow = bool(render_flow and getattr(model, "supports_flow", False))
        span = max(1e-6, stage_end - stage_start)
        interp_end = stage_start + (0.60 * span if will_render_flow else span)
        short_label = _ARCH_SHORT_LABELS.get(resolved_arch, resolved_arch)
        interp_cb = (
            tracker.make_stage_callback(
                f"{stage_prefix}Interpolating {short_label} (K={resolved_k})",
                unit="intervals",
                start_frac=stage_start,
                end_frac=interp_end,
            )
            if tracker is not None
            else None
        )

        inferencer = VideoSlowMoInferencer(
            model,
            device=device,
            amp_dtype=amp_dtype,
            tile_size=tile_size,
            scene_threshold=threshold,
        )
        result = inferencer.interpolate_video(
            input_video,
            out_video,
            output_fps=fps_override,
            slow_audio=bool(slow_audio),
            progress_callback=interp_cb,
        )
        flow_out: Path | None = None
        if will_render_flow:
            flow_cb = (
                tracker.make_stage_callback(
                    f"{stage_prefix}Rendering {short_label} HSV Flow",
                    unit="intervals",
                    start_frac=interp_end,
                    end_frac=stage_end,
                )
                if tracker is not None
                else None
            )
            flow_out, _ = render_flow_video(
                model,
                input_video,
                flow_video,
                device=device,
                amp_dtype=amp_dtype,
                sync_4x=True,
                output_fps=fps_override,
                tile_size=tile_size,
                scene_threshold=threshold,
                progress_callback=flow_cb,
            )
        return _SingleInferenceArtifact(
            arch=resolved_arch,
            context_frames=resolved_k,
            params=params,
            weight_source=weight_source,
            result=result,
            flow_path=flow_out,
            mismatch_note=mismatch_note,
        )
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Inference failed: {exc}") from exc
    finally:
        release_model(model)


def run_single_slowmo(
    video_input: Any,
    *,
    arch: str = "ifnet",
    context_frames: int = 4,
    checkpoint_path: str | Path | None = None,
    tile_mode: str | int | None = "auto",
    enable_scene_cut: bool = True,
    scene_threshold: float = 0.35,
    slow_audio: bool = False,
    output_fps: float = 0.0,
    render_flow: bool = True,
    session_manager: DemoSessionManager | None = None,
    session_key: str = "default",
    device: torch.device | str | None = None,
    progress: Callable[..., Any] | None = None,
) -> tuple[str, str | None, str, list[list[Any]]]:
    """Generate a 4x slow-motion MP4 (+ optional IFNet optical flow MP4) for one model."""
    src_video = _normalize_video_input(video_input)
    manager = session_manager or DemoSessionManager(max_kept_runs=2)
    run_dir = manager.new_run_dir("single", session_key=session_key)
    dev = resolve_device(device)
    tracker = _StageProgressTracker(progress) if progress is not None else None

    artifact = _run_model_slowmo(
        input_video=src_video,
        run_dir=run_dir,
        filename_prefix="slowmo",
        arch=arch,
        context_frames=int(context_frames),
        checkpoint_path=checkpoint_path,
        tile_mode=tile_mode,
        enable_scene_cut=enable_scene_cut,
        scene_threshold=scene_threshold,
        slow_audio=slow_audio,
        output_fps=output_fps,
        render_flow=render_flow,
        device=dev,
        tracker=tracker,
    )
    if tracker is not None:
        tracker.emit(1.0, "Completed 4x slow-mo generation.", force=True)

    res = artifact.result
    notes = [
        f"**Completed 4x slow-mo** with `{_ARCH_LABELS.get(artifact.arch, artifact.arch)}` (`K={artifact.context_frames}`).",
        f"- **Weights**: `{artifact.weight_source}` | **Device**: `{dev}`",
        f"- **Frames**: `{res.input_frames}` -> `{res.output_frames}` at `{res.output_fps:.2f} fps`",
    ]
    if artifact.weight_source.startswith("untrained"):
        notes.append(
            "- *Notice*: No checkpoint provided; random-init weights demonstrate pipeline shape and latency only."
        )
    if artifact.mismatch_note:
        notes.append(f"- *Note*: {artifact.mismatch_note}")
    if render_flow and artifact.flow_path is None:
        notes.append(
            f"- *Flow View*: `{artifact.arch}` does not expose explicit optical flow tensors "
            "(HSV flow rendering is available for `ifnet`)."
        )

    rows = [
        ["Architecture", f"{artifact.arch} (K={artifact.context_frames})"],
        ["Parameters", f"{artifact.params / 1e6:.3f}M"],
        ["Weights", artifact.weight_source],
        ["Resolution", f"{res.width}x{res.height}"],
        ["Frames (In -> Out)", f"{res.input_frames} -> {res.output_frames}"],
        ["FPS (In -> Out)", f"{res.input_fps:.2f} -> {res.output_fps:.2f}"],
        ["Scene Cuts", str(res.scene_cuts)],
        ["Tiles / Interval", str(res.tiles_per_interval)],
        ["Elapsed (s)", f"{res.elapsed_sec:.2f}"],
        ["Peak VRAM (MB)", f"{res.peak_vram_mb:.1f}"],
    ]
    return (
        str(res.output_path),
        str(artifact.flow_path) if artifact.flow_path is not None else None,
        "\n".join(notes),
        rows,
    )


def run_architecture_race(
    video_input: Any,
    *,
    context_frames: int = 4,
    checkpoint_map: dict[str, str | Path | None] | None = None,
    tile_mode: str | int | None = "auto",
    enable_scene_cut: bool = True,
    scene_threshold: float = 0.35,
    slow_audio: bool = False,
    output_fps: float = 0.0,
    session_manager: DemoSessionManager | None = None,
    session_key: str = "default",
    device: torch.device | str | None = None,
    progress: Callable[..., Any] | None = None,
) -> tuple[str, str, list[list[Any]]]:
    """Run FLAVR, IFNet, and EMA-VFI sequentially on the same input clip and build a grid MP4."""
    src_video = _normalize_video_input(video_input)
    k = int(context_frames)
    if k not in VALID_CONTEXT_FRAMES:
        raise gr.Error(f"context_frames must be one of {VALID_CONTEXT_FRAMES}, got {k}.")

    manager = session_manager or DemoSessionManager(max_kept_runs=2)
    run_dir = manager.new_run_dir("race", session_key=session_key)
    dev = resolve_device(device)
    ckpts = checkpoint_map or {}
    tracker = _StageProgressTracker(progress) if progress is not None else None

    panel_videos: dict[str, Path] = {}
    seen_labels: dict[str, int] = {}
    rows: list[list[Any]] = []
    notes: list[str] = [f"**3-Architecture Race** (`K={k}` on `{dev}`):"]

    n_models = len(SUPPORTED_ARCHS)
    model_span = 0.90 / max(1, n_models)
    for slot_idx, arch in enumerate(SUPPORTED_ARCHS):
        slot_start = slot_idx * model_span
        slot_end = (slot_idx + 1) * model_span
        artifact = _run_model_slowmo(
            input_video=src_video,
            run_dir=run_dir,
            filename_prefix=f"race_slot{slot_idx}",
            arch=arch,
            context_frames=k,
            checkpoint_path=ckpts.get(arch),
            tile_mode=tile_mode,
            enable_scene_cut=enable_scene_cut,
            scene_threshold=scene_threshold,
            slow_audio=slow_audio,
            output_fps=output_fps,
            render_flow=False,
            device=dev,
            tracker=tracker,
            stage_start=slot_start,
            stage_end=slot_end,
            stage_prefix=f"[{slot_idx + 1}/{n_models}] ",
        )
        res = artifact.result
        base_label = _ARCH_SHORT_LABELS.get(artifact.arch, artifact.arch.upper())
        seen_count = seen_labels.get(base_label, 0) + 1
        seen_labels[base_label] = seen_count
        panel_label = base_label if seen_count == 1 else f"{base_label} #{seen_count}"

        panel_videos[panel_label] = res.output_path
        rows.append(
            [
                panel_label,
                str(artifact.context_frames),
                f"{artifact.params / 1e6:.3f}",
                artifact.weight_source,
                str(res.input_frames),
                str(res.output_frames),
                f"{res.output_fps:.2f}",
                str(res.scene_cuts),
                str(res.tiles_per_interval),
                f"{res.elapsed_sec:.2f}",
                f"{res.peak_vram_mb:.1f}",
            ]
        )
        if artifact.mismatch_note:
            notes.append(f"- `{panel_label}`: {artifact.mismatch_note}")

    grid_cb = (
        tracker.make_stage_callback(
            "Rendering 3-Model Comparison Grid",
            unit="frames",
            start_frac=0.90,
            end_frac=1.0,
        )
        if tracker is not None
        else None
    )
    try:
        grid_out = render_comparison_grid_video(
            panel_videos,
            run_dir / f"race_comparison_grid_k{k}.mp4",
            progress_callback=grid_cb,
        )
    except Exception as exc:
        raise gr.Error(f"Failed to render comparison grid video: {exc}") from exc

    if tracker is not None:
        tracker.emit(1.0, "Completed 3-Architecture Race.", force=True)
    if any(str(row[3]).startswith("untrained") for row in rows):
        notes.append("- *Notice*: Models without checkpoints used random-init demo weights.")
    return str(grid_out), "\n".join(notes), rows


def discover_default_checkpoints(
    runs_dir: str | Path = "runs",
    *,
    context_frames: int = 4,
) -> tuple[str, str, str]:
    """Scan `runs/` and inspect checkpoint metadata to match each `(arch, K)` slot."""
    base = Path(runs_dir)
    by_arch: dict[str, str] = {arch: "" for arch in SUPPORTED_ARCHS}
    if not base.is_dir():
        return "", "", ""

    try:
        candidates = discover_run_checkpoints(base)
    except FileNotFoundError:
        return "", "", ""

    # Prioritize exact `<arch>_k<K>` directory matches first when present.
    def _priority(path: Path) -> tuple[int, str]:
        parent_name = path.parent.name.lower()
        exact = any(parent_name == f"{a}_k{int(context_frames)}" for a in SUPPORTED_ARCHS)
        return (0 if exact else 1, str(path))

    for ckpt in sorted(candidates, key=_priority):
        try:
            ckpt_arch, ckpt_k = read_checkpoint_model_spec(ckpt)
        except Exception:
            continue
        if ckpt_k == int(context_frames) and ckpt_arch in by_arch and not by_arch[ckpt_arch]:
            by_arch[ckpt_arch] = str(ckpt)

    return by_arch["flavr"], by_arch["ifnet"], by_arch["emavfi"]


def discover_checkpoint_choices(
    runs_dir: str | Path = "runs",
    *,
    extra_checkpoint: str | Path | None = None,
) -> list[str]:
    """Return dropdown choices starting with the no-checkpoint option followed by `*.pt` paths."""
    priority = {"best_psnr.pt": 0, "best_lpips.pt": 1, "last.pt": 2}
    found: list[Path] = []
    base = Path(runs_dir)
    if base.is_dir():
        found = sorted(
            (p for p in base.rglob("*.pt") if p.is_file()),
            key=lambda p: (str(p.parent), priority.get(p.name, 3), p.name),
        )

    choices: list[str] = [_NO_CHECKPOINT_LABEL]
    seen_resolved: set[Path] = set()
    for p in found:
        resolved = p.resolve()
        if resolved not in seen_resolved:
            seen_resolved.add(resolved)
            choices.append(str(p))

    for alias in ("film", "film-fp32"):
        if alias not in choices:
            choices.append(alias)

    if extra_checkpoint is not None:
        extra_str = str(extra_checkpoint).strip()
        if extra_str and extra_str != _NO_CHECKPOINT_LABEL and extra_str not in choices:
            extra_path = Path(extra_str)
            if is_film_alias(extra_str) or extra_path.resolve() not in seen_resolved:
                choices.append(extra_str)
    return choices


def _extract_ckpt_path(dropdown_val: Any, uploaded_file: Any) -> str:
    """Resolve the active checkpoint path from an uploaded file or dropdown selection."""
    if uploaded_file is not None:
        if isinstance(uploaded_file, (str, Path)):
            text = str(uploaded_file).strip()
            if text:
                return text
        elif isinstance(uploaded_file, dict):
            raw = uploaded_file.get("path") or uploaded_file.get("name")
            if raw and str(raw).strip():
                return str(raw).strip()

    if dropdown_val is not None:
        text = str(dropdown_val).strip()
        if text and text != _NO_CHECKPOINT_LABEL:
            return text
    return ""


def inspect_checkpoint_for_ui(
    checkpoint_path: str | Path | None,
    *,
    fallback_arch: str = "ifnet",
    fallback_k: int = 4,
) -> tuple[str, int, bool, str]:
    """Inspect `.pt` metadata and return `(arch, K, manual_interactive, info_markdown)`."""
    safe_arch = fallback_arch if fallback_arch in SUPPORTED_ARCHS else "ifnet"
    safe_k = int(fallback_k) if int(fallback_k) in VALID_CONTEXT_FRAMES else 4

    ckpt_text = str(checkpoint_path).strip() if checkpoint_path is not None else ""
    if not ckpt_text or ckpt_text == _NO_CHECKPOINT_LABEL:
        return (
            safe_arch,
            safe_k,
            True,
            "*No checkpoint selected — choose Architecture & Context Frames manually (untrained demo weights).*",
        )

    if is_film_alias(ckpt_text):
        return (
            safe_arch,
            2,
            False,
            f"**Detected Checkpoint**: `{_ARCH_LABELS['film']}` · `K=2` · `{ckpt_text}`",
        )

    ckpt = Path(ckpt_text)
    if not ckpt.is_file():
        return (
            safe_arch,
            safe_k,
            True,
            f"**Warning**: Checkpoint file not found: `{ckpt_text}`.",
        )

    try:
        detected_arch, detected_k = read_checkpoint_model_spec(ckpt)
    except Exception as exc:
        return (
            safe_arch,
            safe_k,
            True,
            f"**Warning**: Could not infer architecture from `{ckpt.name}` ({exc}).",
        )

    if detected_arch == "film" or is_torchscript_archive(ckpt):
        return (
            safe_arch,
            2,
            False,
            f"**Detected Checkpoint**: `{_ARCH_LABELS['film']}` · `K=2` · `{ckpt.name}`",
        )

    if detected_arch not in SUPPORTED_ARCHS or detected_k not in VALID_CONTEXT_FRAMES:
        return (
            safe_arch,
            safe_k,
            True,
            f"**Warning**: Unsupported metadata in `{ckpt.name}` (`arch={detected_arch}`, `K={detected_k}`).",
        )

    arch_label = _ARCH_LABELS.get(detected_arch, detected_arch)
    return (
        detected_arch,
        int(detected_k),
        False,
        f"**Detected Checkpoint**: `{arch_label}` · `K={detected_k}` · `{ckpt.name}`",
    )


def _guard_ui_call[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    try:
        return fn(*args, **kwargs)
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def build_demo(
    default_checkpoint: str | Path | None = None,
    workspace_dir: str | Path | None = None,
    runs_dir: str | Path = "runs",
) -> gr.Blocks:
    """Construct the interactive Gradio 6 Blocks application for 4x VFI."""
    session_manager = DemoSessionManager(workspace_dir=workspace_dir, max_kept_runs=6)
    default_ckpt_str = str(default_checkpoint).strip() if default_checkpoint else ""
    ckpt_choices = discover_checkpoint_choices(runs_dir, extra_checkpoint=default_ckpt_str or None)
    initial_dropdown_val = _NO_CHECKPOINT_LABEL
    if default_ckpt_str:
        if is_film_alias(default_ckpt_str):
            alias = default_ckpt_str.lower()
            initial_dropdown_val = alias if alias in ckpt_choices else default_ckpt_str
        else:
            default_resolved = Path(default_ckpt_str).resolve()
            match = next(
                (
                    c
                    for c in ckpt_choices
                    if c != _NO_CHECKPOINT_LABEL
                    and not is_film_alias(c)
                    and Path(c).resolve() == default_resolved
                ),
                default_ckpt_str,
            )
            initial_dropdown_val = match

    init_arch, init_k, init_interactive, init_ckpt_info = inspect_checkpoint_for_ui(
        default_ckpt_str or None
    )

    default_race_ckpts = {"flavr": "", "ifnet": "", "emavfi": ""}
    if default_ckpt_str and Path(default_ckpt_str).is_file():
        try:
            ckpt_arch, _ = read_checkpoint_model_spec(default_ckpt_str)
            if ckpt_arch in default_race_ckpts:
                default_race_ckpts[ckpt_arch] = default_ckpt_str
        except Exception:
            pass

    def _on_load_sample() -> str:
        return _guard_ui_call(
            lambda: str(create_demo_sample_video(session_manager.new_sample_path()))
        )

    def _on_refresh_ckpts(
        cur_dropdown: str,
        cur_file: Any,
        cur_arch: str,
        cur_k: int,
    ) -> tuple[Any, Any, Any, str]:
        extra = _extract_ckpt_path(cur_dropdown, None) or None
        new_choices = discover_checkpoint_choices(runs_dir, extra_checkpoint=extra)
        keep_val = cur_dropdown if cur_dropdown in new_choices else _NO_CHECKPOINT_LABEL
        active_ckpt = _extract_ckpt_path(keep_val, cur_file)
        arch, k, manual_interactive, info_md = inspect_checkpoint_for_ui(
            active_ckpt, fallback_arch=cur_arch, fallback_k=int(cur_k)
        )
        return (
            gr.update(choices=new_choices, value=keep_val),
            gr.update(value=arch, interactive=manual_interactive),
            gr.update(value=k, interactive=manual_interactive),
            info_md,
        )

    def _on_dropdown_ckpt_change(
        dropdown_val: str,
        cur_arch: str,
        cur_k: int,
    ) -> tuple[Any, Any, Any, str]:
        selected = _extract_ckpt_path(dropdown_val, None)
        arch, k, manual_interactive, info_md = inspect_checkpoint_for_ui(
            selected, fallback_arch=cur_arch, fallback_k=int(cur_k)
        )
        return (
            gr.update(value=None),
            gr.update(value=arch, interactive=manual_interactive),
            gr.update(value=k, interactive=manual_interactive),
            info_md,
        )

    def _on_file_ckpt_upload(
        uploaded_file: Any,
        cur_arch: str,
        cur_k: int,
    ) -> tuple[Any, Any, Any, str]:
        uploaded = _extract_ckpt_path(None, uploaded_file)
        arch, k, manual_interactive, info_md = inspect_checkpoint_for_ui(
            uploaded, fallback_arch=cur_arch, fallback_k=int(cur_k)
        )
        return (
            gr.update(value=_NO_CHECKPOINT_LABEL),
            gr.update(value=arch, interactive=manual_interactive),
            gr.update(value=k, interactive=manual_interactive),
            info_md,
        )

    def _on_file_ckpt_clear(
        dropdown_val: str,
        cur_arch: str,
        cur_k: int,
    ) -> tuple[Any, Any, str]:
        selected = _extract_ckpt_path(dropdown_val, None)
        arch, k, manual_interactive, info_md = inspect_checkpoint_for_ui(
            selected, fallback_arch=cur_arch, fallback_k=int(cur_k)
        )
        return (
            gr.update(value=arch, interactive=manual_interactive),
            gr.update(value=k, interactive=manual_interactive),
            info_md,
        )

    def _on_single_run(
        video_in: Any,
        arch: str,
        k: int,
        ckpt_dropdown: str,
        ckpt_file: Any,
        tile_mode: str,
        scene_cut: bool,
        scene_thresh: float,
        slow_audio: bool,
        out_fps: float,
        show_flow: bool,
        session_id: str,
        progress: gr.Progress = _GRADIO_PROGRESS,
    ) -> tuple[str, str | None, str, list[list[Any]]]:
        ckpt = _extract_ckpt_path(ckpt_dropdown, ckpt_file)
        return _guard_ui_call(
            run_single_slowmo,
            video_in,
            arch=arch,
            context_frames=int(k),
            checkpoint_path=ckpt,
            tile_mode=tile_mode,
            enable_scene_cut=scene_cut,
            scene_threshold=scene_thresh,
            slow_audio=slow_audio,
            output_fps=out_fps,
            render_flow=show_flow,
            session_manager=session_manager,
            session_key=session_id or "default",
            progress=progress,
        )

    def _on_race_run(
        video_in: Any,
        k: int,
        flavr_ckpt: str,
        ifnet_ckpt: str,
        emavfi_ckpt: str,
        tile_mode: str,
        scene_cut: bool,
        scene_thresh: float,
        slow_audio: bool,
        out_fps: float,
        session_id: str,
        progress: gr.Progress = _GRADIO_PROGRESS,
    ) -> tuple[str, str, list[list[Any]]]:
        return _guard_ui_call(
            run_architecture_race,
            video_in,
            context_frames=int(k),
            checkpoint_map={"flavr": flavr_ckpt, "ifnet": ifnet_ckpt, "emavfi": emavfi_ckpt},
            tile_mode=tile_mode,
            enable_scene_cut=scene_cut,
            scene_threshold=scene_thresh,
            slow_audio=slow_audio,
            output_fps=out_fps,
            session_manager=session_manager,
            session_key=session_id or "default",
            progress=progress,
        )

    with gr.Blocks(title="Deep Frame Generation (dfg) — 4x Slow-Mo Studio") as demo:
        session_id_state = gr.State(value=lambda: uuid.uuid4().hex[:8])
        gr.Markdown(
            "# Deep Frame Generation (`dfg`) — 4x Slow-Motion VFI Studio\n"
            "Compare **FLAVR** (3D U-Net), **IFNet** (Coarse-to-Fine Optical Flow), and "
            "**EMA-VFI** (Hybrid Cross-Frame Attention Transformer) at 4x slow-motion."
        )

        with gr.Tabs():
            with gr.Tab("Single Model 4x Slow-Mo"):
                with gr.Row():
                    with gr.Column(scale=1):
                        s_video_in = gr.Video(
                            label="Input Video Clip",
                            sources=["upload"],
                            include_audio=True,
                        )
                        s_sample_btn = gr.Button("Load Sample Motion Clip", variant="secondary")
                        with gr.Row():
                            s_ckpt_dropdown = gr.Dropdown(
                                choices=ckpt_choices,
                                value=initial_dropdown_val,
                                allow_custom_value=True,
                                label="Checkpoint (.pt) from runs/ (auto-infers architecture & K)",
                                scale=4,
                            )
                            s_refresh_btn = gr.Button("Refresh .pt", variant="secondary", scale=1)
                        s_ckpt_file = gr.File(
                            label="Or Upload / Browse .pt Checkpoint",
                            file_types=[".pt"],
                            type="filepath",
                        )
                        s_ckpt_info = gr.Markdown(init_ckpt_info)
                        s_arch = gr.Dropdown(
                            choices=list(SUPPORTED_ARCHS),
                            value=init_arch,
                            interactive=init_interactive,
                            label="Architecture (auto-set when .pt selected)",
                        )
                        s_k = gr.Radio(
                            choices=list(VALID_CONTEXT_FRAMES),
                            value=init_k,
                            interactive=init_interactive,
                            label="Context Frames (K) (auto-set when .pt selected)",
                        )
                        with gr.Row():
                            s_tile = gr.Dropdown(
                                choices=_TILE_CHOICES,
                                value="auto",
                                label="Spatial Tiling",
                            )
                            s_fps = gr.Number(
                                value=0.0,
                                label="Output FPS (0 = keep input FPS for 4x slow-mo)",
                                precision=2,
                            )
                        with gr.Row():
                            s_scene_cut = gr.Checkbox(value=True, label="Enable Scene-Cut Reset")
                            s_scene_thresh = gr.Slider(
                                minimum=0.05,
                                maximum=0.95,
                                step=0.05,
                                value=0.35,
                                label="Scene-Cut Threshold",
                            )
                        with gr.Row():
                            s_slow_audio = gr.Checkbox(value=False, label="Slow Audio 0.25x")
                            s_render_flow = gr.Checkbox(
                                value=True, label="Render HSV Flow (IFNet only)"
                            )
                        s_run_btn = gr.Button("Generate 4x Slow-Mo", variant="primary")

                    with gr.Column(scale=1):
                        s_video_out = gr.Video(label="4x Slow-Motion Output", include_audio=True)
                        s_flow_out = gr.Video(
                            label="Optical Flow t->0 (IFNet HSV)", include_audio=False
                        )
                        s_status = gr.Markdown(
                            "Upload a clip or load the sample clip to run 4x interpolation."
                        )
                        s_table = gr.Dataframe(
                            headers=_SINGLE_TABLE_HEADERS,
                            datatype="str",
                            interactive=False,
                            wrap=True,
                            label="Run Telemetry",
                        )

                s_sample_btn.click(fn=_on_load_sample, outputs=[s_video_in])
                s_refresh_btn.click(
                    fn=_on_refresh_ckpts,
                    inputs=[s_ckpt_dropdown, s_ckpt_file, s_arch, s_k],
                    outputs=[s_ckpt_dropdown, s_arch, s_k, s_ckpt_info],
                )
                s_ckpt_dropdown.input(
                    fn=_on_dropdown_ckpt_change,
                    inputs=[s_ckpt_dropdown, s_arch, s_k],
                    outputs=[s_ckpt_file, s_arch, s_k, s_ckpt_info],
                )
                s_ckpt_file.upload(
                    fn=_on_file_ckpt_upload,
                    inputs=[s_ckpt_file, s_arch, s_k],
                    outputs=[s_ckpt_dropdown, s_arch, s_k, s_ckpt_info],
                )
                s_ckpt_file.clear(
                    fn=_on_file_ckpt_clear,
                    inputs=[s_ckpt_dropdown, s_arch, s_k],
                    outputs=[s_arch, s_k, s_ckpt_info],
                )
                s_run_btn.click(
                    fn=_on_single_run,
                    inputs=[
                        s_video_in,
                        s_arch,
                        s_k,
                        s_ckpt_dropdown,
                        s_ckpt_file,
                        s_tile,
                        s_scene_cut,
                        s_scene_thresh,
                        s_slow_audio,
                        s_fps,
                        s_render_flow,
                        session_id_state,
                    ],
                    outputs=[s_video_out, s_flow_out, s_status, s_table],
                )

            with gr.Tab("Architecture Race (FLAVR vs IFNet vs EMA-VFI)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        r_video_in = gr.Video(
                            label="Shared Input Video Clip",
                            sources=["upload"],
                            include_audio=True,
                        )
                        with gr.Row():
                            r_sample_btn = gr.Button("Load Sample Motion Clip", variant="secondary")
                            r_discover_btn = gr.Button("Auto-fill from runs/", variant="secondary")
                        r_k = gr.Radio(
                            choices=list(VALID_CONTEXT_FRAMES),
                            value=4,
                            label="Context Frames (K)",
                        )
                        r_flavr_ckpt = gr.Textbox(
                            value=default_race_ckpts["flavr"],
                            label="FLAVR Checkpoint (optional)",
                            placeholder="runs/flavr_k4/best_psnr.pt",
                        )
                        r_ifnet_ckpt = gr.Textbox(
                            value=default_race_ckpts["ifnet"],
                            label="IFNet Checkpoint (optional)",
                            placeholder="runs/ifnet_k4/best_psnr.pt",
                        )
                        r_emavfi_ckpt = gr.Textbox(
                            value=default_race_ckpts["emavfi"],
                            label="EMA-VFI Checkpoint (optional)",
                            placeholder="runs/emavfi_k4/best_psnr.pt",
                        )
                        with gr.Row():
                            r_tile = gr.Dropdown(
                                choices=_TILE_CHOICES,
                                value="auto",
                                label="Spatial Tiling",
                            )
                            r_fps = gr.Number(
                                value=0.0,
                                label="Output FPS (0 = keep input FPS for 4x slow-mo)",
                                precision=2,
                            )
                        with gr.Row():
                            r_scene_cut = gr.Checkbox(value=True, label="Enable Scene-Cut Reset")
                            r_scene_thresh = gr.Slider(
                                minimum=0.05,
                                maximum=0.95,
                                step=0.05,
                                value=0.35,
                                label="Scene-Cut Threshold",
                            )
                        r_slow_audio = gr.Checkbox(value=False, label="Slow Audio 0.25x")
                        r_run_btn = gr.Button("Run 3-Architecture Race", variant="primary")

                    with gr.Column(scale=1):
                        r_grid_out = gr.Video(
                            label="Synchronized 3-Model Comparison Grid", include_audio=True
                        )
                        r_status = gr.Markdown(
                            "Run all 3 architectures sequentially and inspect the side-by-side output."
                        )
                        r_table = gr.Dataframe(
                            headers=_RACE_TABLE_HEADERS,
                            datatype="str",
                            interactive=False,
                            wrap=True,
                            label="Architecture Telemetry Comparison",
                        )

                r_sample_btn.click(fn=_on_load_sample, outputs=[r_video_in])
                r_discover_btn.click(
                    fn=lambda k: _guard_ui_call(
                        discover_default_checkpoints, runs_dir, context_frames=int(k)
                    ),
                    inputs=[r_k],
                    outputs=[r_flavr_ckpt, r_ifnet_ckpt, r_emavfi_ckpt],
                )
                r_run_btn.click(
                    fn=_on_race_run,
                    inputs=[
                        r_video_in,
                        r_k,
                        r_flavr_ckpt,
                        r_ifnet_ckpt,
                        r_emavfi_ckpt,
                        r_tile,
                        r_scene_cut,
                        r_scene_thresh,
                        r_slow_audio,
                        r_fps,
                        session_id_state,
                    ],
                    outputs=[r_grid_out, r_status, r_table],
                )

    demo.dfg_session_manager = session_manager  # type: ignore[attr-defined]
    return demo


def launch_demo(
    *,
    default_checkpoint: str | Path | None = None,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
    quiet: bool = False,
    prevent_thread_lock: bool = False,
    workspace_dir: str | Path | None = None,
) -> tuple[Any, str, str]:
    """Build and launch the Gradio 6 demo server cleanly."""
    demo = build_demo(default_checkpoint=default_checkpoint, workspace_dir=workspace_dir)
    session_manager: DemoSessionManager = demo.dfg_session_manager  # type: ignore[attr-defined]
    return demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        quiet=quiet,
        prevent_thread_lock=prevent_thread_lock,
        show_error=True,
        theme=gr.themes.Soft(),
        allowed_paths=[str(session_manager.root_dir)],
    )
