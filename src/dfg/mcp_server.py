"""Custom dfg-lab MCP server exposing GPU, model profiling, experiment runs, and ffprobe tools."""

from __future__ import annotations

import contextlib
import gc
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from dfg.config import SUPPORTED_ARCHS, VALID_CONTEXT_FRAMES, is_strict_int

mcp = MCPServer("dfg-lab")

_MAX_PROFILE_DIM = 4096
_MAX_SCAN_FILES = 500


def _resolve_workspace_root() -> Path:
    """Resolve repository root when running inside the repo tree, falling back to CWD."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


def _resolve_dir_arg(dir_arg: str) -> Path:
    """Resolve directory argument relative to workspace root if not absolute."""
    path = Path(dir_arg)
    if path.is_absolute():
        return path
    return _resolve_workspace_root() / path


@mcp.tool()
def inspect_gpu_status() -> dict[str, Any]:
    """Return local CUDA availability, device name, VRAM capacity, and bf16 support."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu"}

    try:
        idx = torch.cuda.current_device()
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        props = torch.cuda.get_device_properties(idx)
        return {
            "cuda_available": True,
            "device_index": idx,
            "device_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "total_vram_mb": round(total_bytes / (1024**2), 1),
            "free_vram_mb": round(free_bytes / (1024**2), 1),
            "allocated_vram_mb": round(torch.cuda.memory_allocated(idx) / (1024**2), 1),
        }
    except RuntimeError as exc:
        return {"cuda_available": False, "device": "cpu", "error": str(exc)}


@mcp.tool()
def inspect_model_profile(
    arch: str,
    context_frames: int = 4,
    height: int = 256,
    width: int = 256,
) -> dict[str, Any]:
    """Build a dfg model and measure parameter count, output shape, latency, and peak VRAM."""
    import torch

    if arch not in SUPPORTED_ARCHS:
        return {
            "status": "error",
            "message": f"Unsupported arch: {arch!r}; expected one of {SUPPORTED_ARCHS}",
        }
    if not is_strict_int(context_frames) or context_frames not in VALID_CONTEXT_FRAMES:
        return {
            "status": "error",
            "message": f"context_frames must be int 2 or 4, got {context_frames!r}",
        }
    if (
        not is_strict_int(height)
        or not is_strict_int(width)
        or not (1 <= height <= _MAX_PROFILE_DIM)
        or not (1 <= width <= _MAX_PROFILE_DIM)
    ):
        return {
            "status": "error",
            "message": f"height and width must be ints in [1, {_MAX_PROFILE_DIM}], got ({height!r}, {width!r})",
        }

    try:
        from dfg.models import build_model
        from dfg.models.base import count_parameters
    except ImportError as exc:
        return {
            "status": "not_implemented_yet",
            "message": f"Model registry not available yet: {exc}",
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    anchors = None
    out = None

    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model = build_model(arch=arch, context_frames=context_frames).to(device).eval()
        params = count_parameters(model)
        anchors = torch.rand(1, context_frames, 3, height, width, device=device)

        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16
            else contextlib.nullcontext()
        )

        # Warmup pass so kernel JIT/allocation does not skew latency.
        with torch.no_grad(), amp_ctx:
            _ = model.predict_interval(anchors, timesteps=(0.25, 0.5, 0.75))
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        with torch.no_grad(), amp_ctx:
            out = model.predict_interval(anchors, timesteps=(0.25, 0.5, 0.75))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            if device.type == "cuda"
            else 0.0
        )
        return {
            "status": "ok",
            "arch": arch,
            "context_frames": context_frames,
            "input_hw": [height, width],
            "output_shape": list(out.frames.shape),
            "params": params,
            "params_millions": round(params / 1e6, 3),
            "forward_ms": round(elapsed_ms, 2),
            "peak_vram_mb": peak_vram_mb,
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    finally:
        del out, anchors, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


@mcp.tool()
def list_experiment_runs(
    runs_dir: str = "runs",
    results_dir: str = "results",
) -> dict[str, Any]:
    """List training run directories, checkpoints, TensorBoard logs, and benchmark outputs."""
    runs_root = _resolve_dir_arg(runs_dir)
    results_root = _resolve_dir_arg(results_dir)

    run_summaries: list[dict[str, Any]] = []
    if runs_root.is_dir():
        try:
            for entry in sorted(runs_root.iterdir()):
                if entry.is_dir():
                    checkpoints = sorted(p.name for p in entry.glob("*.pt") if p.is_file())
                    has_tb = any(p.is_file() for p in entry.rglob("events.out.tfevents.*"))
                    run_summaries.append(
                        {
                            "name": entry.name,
                            "checkpoints": checkpoints,
                            "has_tensorboard": has_tb,
                        }
                    )
        except OSError as exc:
            return {"status": "error", "message": f"Failed scanning {runs_root}: {exc}"}

    result_files: list[str] = []
    truncated = False
    if results_root.is_dir():
        try:
            for p in sorted(results_root.rglob("*")):
                if p.is_file():
                    result_files.append(str(p.relative_to(results_root)))
                    if len(result_files) >= _MAX_SCAN_FILES:
                        truncated = True
                        break
        except OSError as exc:
            return {"status": "error", "message": f"Failed scanning {results_root}: {exc}"}

    payload: dict[str, Any] = {"runs": run_summaries, "result_files": result_files}
    if truncated:
        payload["results_truncated"] = True
    return payload


@mcp.tool()
def probe_video_clip(video_path: str) -> dict[str, Any]:
    """Probe a video file using ffprobe and return resolution, FPS, frame count, and audio status."""
    path = _resolve_dir_arg(video_path)
    if not path.is_file():
        return {"status": "error", "message": f"File not found: {video_path}"}

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,nb_frames",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
    except FileNotFoundError:
        return {"status": "error", "message": "ffprobe binary not found in PATH"}
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": f"ffprobe timed out probing {video_path}"}

    if proc.returncode != 0:
        return {"status": "error", "message": proc.stderr.strip() or "ffprobe failed"}

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {"status": "error", "message": f"Invalid JSON from ffprobe: {exc}"}

    streams = payload.get("streams") or []
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        return {"status": "error", "message": f"No video stream found in {video_path}"}

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    fmt = payload.get("format") or {}
    raw_duration = fmt.get("duration") if isinstance(fmt, dict) else None
    duration_sec: float | None = None
    if isinstance(raw_duration, (int, float)):
        val = float(raw_duration)
        if math.isfinite(val):
            duration_sec = val
    elif isinstance(raw_duration, str) and raw_duration.strip():
        try:
            val = float(raw_duration)
            if math.isfinite(val):
                duration_sec = val
        except ValueError:
            duration_sec = None

    return {
        "status": "ok",
        "path": str(path),
        "video": video_stream,
        "has_audio": has_audio,
        "duration_sec": duration_sec,
    }


def main() -> None:
    """Run the dfg-lab MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
