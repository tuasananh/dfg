"""Custom dfg-lab MCP server exposing GPU, model profiling, experiment runs, and ffprobe tools."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("dfg-lab")


@mcp.tool()
def inspect_gpu_status() -> dict[str, Any]:
    """Return local CUDA availability, device name, VRAM capacity, and bf16 support."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu"}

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


@mcp.tool()
def inspect_model_profile(
    arch: str,
    context_frames: int = 4,
    height: int = 256,
    width: int = 256,
) -> dict[str, Any]:
    """Build a dfg model and measure parameter count, output shape, latency, and peak VRAM."""
    import torch

    if arch not in {"flavr", "ifnet", "emavfi"}:
        return {"status": "error", "message": f"Unsupported arch: {arch!r}"}
    if context_frames not in {2, 4}:
        return {"status": "error", "message": f"context_frames must be 2 or 4, got {context_frames}"}

    try:
        from dfg.models import build_model
        from dfg.models.base import count_parameters
    except ImportError as exc:
        return {
            "status": "not_implemented_yet",
            "message": f"Model registry not available yet: {exc}",
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(arch=arch, context_frames=context_frames).to(device).eval()
    params = count_parameters(model)
    anchors = torch.rand(1, context_frames, 3, height, width, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.no_grad()
        )
        with amp_ctx:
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


@mcp.tool()
def list_experiment_runs(
    runs_dir: str = "runs",
    results_dir: str = "results",
) -> dict[str, Any]:
    """List training run directories, checkpoints, TensorBoard logs, and benchmark outputs."""
    runs_root = Path(runs_dir)
    results_root = Path(results_dir)

    run_summaries: list[dict[str, Any]] = []
    if runs_root.exists():
        for entry in sorted(runs_root.iterdir()):
            if entry.is_dir():
                checkpoints = sorted(p.name for p in entry.glob("*.pt"))
                has_tb = any(entry.rglob("events.out.tfevents.*"))
                run_summaries.append(
                    {
                        "name": entry.name,
                        "checkpoints": checkpoints,
                        "has_tensorboard": has_tb,
                    }
                )

    result_files: list[str] = []
    if results_root.exists():
        result_files = sorted(
            str(p.relative_to(results_root)) for p in results_root.rglob("*") if p.is_file()
        )

    return {"runs": run_summaries, "result_files": result_files}


@mcp.tool()
def probe_video_clip(video_path: str) -> dict[str, Any]:
    """Probe a video file using ffprobe and return resolution, FPS, frame count, and audio status."""
    path = Path(video_path)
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
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"status": "error", "message": proc.stderr.strip() or "ffprobe failed"}

    payload = json.loads(proc.stdout)
    streams = payload.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return {
        "status": "ok",
        "path": str(path),
        "video": video_stream,
        "has_audio": has_audio,
        "duration_sec": float(payload.get("format", {}).get("duration", 0.0)),
    }


def main() -> None:
    """Run the dfg-lab MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
