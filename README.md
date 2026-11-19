# Deep Frame Generation (`dfg`)

4x slow-motion video frame interpolation (VFI) suite comparing three capacity-matched deep architectures across 2-frame (`[I_0, I_1]`) and 4-frame (`[I_{-1}, I_0, I_1, I_2]`) temporal context windows, predicting `[I_{0.25}, I_{0.50}, I_{0.75}]` for every input interval.

## Architecture Matrix (~9.86M–10.32M Parameters)

| Architecture | Paradigm | `K=2` Params | `K=4` Params | Default Batch (RTX 4080 12 GB) | Configs |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`flavr`** (`FLAVRNet`) | Flow-free `(2+1)D` spatiotemporal 3D U-Net | `9.859M` | `9.988M` | `4` (`patch=256`, `bf16`) | `configs/experiments/flavr_k{2,4}.yaml` |
| **`ifnet`** (`IFNet`) | Coarse-to-fine optical flow + backward warp + occlusion mask + `RefineUNet` | `10.185M` | `10.317M` | `8` (`patch=256`, `bf16`) | `configs/experiments/ifnet_k{2,4}.yaml` |
| **`emavfi`** (`EMAVFINet`) | Hybrid CNN + `8x8` shifted-window cross-frame attention Transformer | `10.108M` | `10.138M` | `4` (`patch=256`, `bf16`) | `configs/experiments/emavfi_k{2,4}.yaml` |

### Shared Engineering Guarantees
- **Standardized Tensor Contract**: Inputs are `(B, K, 3, H, W)` normalized to `[0, 1]` (`K ∈ {2, 4}`); `predict_interval()` yields `(B, 3, 3, H, W)` for `(0.25, 0.50, 0.75)` and `predict_at_t()` yields `(B, 1, 3, H, W)`.
- **Spatial Alignment**: Arbitrary resolutions are padded with `pad_to_multiple(..., multiple=64)` (`128` for `FILMNet`) and cropped with `unpad()` via [`src/dfg/models/base.py`](src/dfg/models/base.py).
- **Zero Split Leakage**: Datasets partition strictly by clip directory (`clip_id`) in `manifest.json`.
- **Composite Loss**: Charbonnier (`weight=1.0`, `eps=1e-3`) + 4-level Laplacian pyramid (`weight=0.5`) + `float32`-cast VGG/Alex LPIPS (`weight=0.05` in [`configs/base.yaml`](configs/base.yaml)) + optional VGG-16 Gram-matrix style loss (`style_weight`).
- **Pretrained `FILM` Backend (`film`)**: Built-in `FILMNet` adapter ([`src/dfg/models/film.py`](src/dfg/models/film.py)) supporting `--checkpoint film` (`film-fp16` / `film-fp32`, auto-cached from HuggingFace) or local TorchScript `.pt` exports with Google Research's recursive `t=0.5` bisection (`0.5 -> 0.25, 0.75`) for large non-rigid motion.
- **Streaming Video I/O & Inference**: Constant-memory FFmpeg subprocess pipes (`yuv420p` / `libx264`), `768`-pixel raised-cosine spatial tiling, static-background flow-bleed suppression, optional `0.25x` audio slowdown (`atempo=0.5,atempo=0.5`), and MAD hard scene-cut frame duplication (`threshold=0.35`).

## Quickstart

### 1. Environment
System dependencies (Arch Linux): Python 3.12 (`<3.13`), `uv`, `ffmpeg` (with `ffprobe`), and NVIDIA CUDA drivers for GPU acceleration.

```bash
uv sync
uv run dfg version
```

### 2. Prepare Data
Generate a synthetic moving-texture benchmark dataset, convert local MP4s, or download GoPro / Adobe240:

```bash
# Fast local synthetic benchmark (clip-isolated train/val/test)
uv run dfg prepare-synthetic --out-dir data/synthetic_smoke

# Custom MP4 clip(s)
uv run dfg prepare-mp4 path/to/clip_or_dir --out-dir data/custom_clips

# Standard VFI datasets (auto-download or pass pre-downloaded archive via --archive-path)
uv run dfg prepare-dataset gopro --out-dir data/gopro
uv run dfg prepare-dataset adobe240 --out-dir data/adobe240
```

### 3. Train Models
All 6 experiment configs inherit from [`configs/base.yaml`](configs/base.yaml). Any dot-path setting can be overridden from the CLI:

```bash
# Quick smoke run on synthetic data
uv run dfg train configs/smoke.yaml

# Train a full experiment config with custom manifest/epochs
uv run dfg train configs/experiments/ifnet_k4.yaml \
  --manifest data/gopro/manifest.json \
  --epochs 40 \
  --output-dir runs/ifnet_k4

# Re-running the same command auto-resumes from <output_dir>/last.pt if interrupted (Ctrl+C).
# Pass --fresh to restart from Epoch 1, or --resume <path> for a custom checkpoint:
uv run dfg train configs/experiments/emavfi_k4.yaml --fresh
uv run dfg train configs/experiments/emavfi_k4.yaml --resume runs/emavfi_k4_stage1/best_psnr.pt
```

### 4. Evaluate & Compare Architectures
Benchmark one or more checkpoints across `PSNR`, `SSIM`, `LPIPS`, `temporal_flicker`, parameter count, GMACs, 4x FPS, and peak VRAM:

```bash
# Single checkpoint evaluation + JSON export
uv run dfg eval runs/ifnet_k4/best_psnr.pt --split test --out-json results/ifnet_k4.json

# Compare multiple checkpoints and write CSV, Markdown, Pareto PNG (+ optional grid/flow MP4s)
uv run dfg compare \
  --runs-dir runs \
  --manifest data/synthetic_smoke/manifest.json \
  --out-dir results/compare \
  --sample-video path/to/sample.mp4
```

Generated report artifacts under `--out-dir`:
- `benchmark_summary.csv` and `benchmark_summary.md`
- `quality_vs_latency.png` (side-by-side `PSNR` vs `4x Output FPS` and `LPIPS` vs `4x Output FPS` scatter charts, colored by architecture and shaped by context `K`)
- Optional `compare_grid.mp4`, `ifnet_flow.mp4` (`t->0` HSV optical flow for `IFNet`), and `error_heatmap.mp4` (when `--gt-video` is supplied)

### 5. Render 4x Slow-Motion Videos

```bash
# Using a trained dfg checkpoint
uv run dfg slowmo input.mp4 output_4x.mp4 \
  --checkpoint runs/ifnet_k4/best_psnr.pt \
  --tile-size auto \
  --slow-audio \
  --flow-out output_flow.mp4

# Using pretrained Google FILM (auto-fetched on first run)
uv run dfg slowmo input.mp4 output_film_4x.mp4 \
  --checkpoint film \
  --tile-size auto
```

### 6. Interactive Gradio Studio
Launch the Gradio 6 app with **Single Model 4x Slow-Mo** (including HSV optical flow preview and telemetry) and **Architecture Race (FLAVR vs IFNet vs EMA-VFI)** comparison grid:

```bash
uv run dfg demo --checkpoint runs/ifnet_k4/best_psnr.pt --port 7860
```

## Agent Tooling (`dfg-lab` MCP & Skills)
- **MCP Server** (`uv run dfg mcp` / `dfg-mcp`): Exposes `inspect_gpu_status`, `inspect_model_profile`, `list_experiment_runs`, and `probe_video_clip` in [`src/dfg/mcp_server.py`](src/dfg/mcp_server.py) (plugin manifest in [`plugin.json`](.agents/plugins/dfg-dev/plugin.json) and MCP launcher in [`mcp_config.json`](.agents/plugins/dfg-dev/mcp_config.json)).
- **Project Skills**:
  - [`.agents/skills/vfi-architecture-contracts/SKILL.md`](.agents/skills/vfi-architecture-contracts/SKILL.md)
  - [`.agents/skills/ffmpeg-video-qa/SKILL.md`](.agents/skills/ffmpeg-video-qa/SKILL.md)
  - [`.agents/skills/rtx4080-training-ops/SKILL.md`](.agents/skills/rtx4080-training-ops/SKILL.md)
  - [`.agents/skills/stage-review-protocol/SKILL.md`](.agents/skills/stage-review-protocol/SKILL.md)

## Repository Layout

```text
configs/                 # Base YAML, smoke YAML, and 6 experiment configs (flavr/ifnet/emavfi x k2/k4)
src/dfg/
  app.py                 # Gradio 6 interactive 4x slow-mo studio & 3-architecture race
  cli.py                 # Unified Typer + Rich CLI (`dfg ...`)
  config.py              # Validated YAML config loader with dot-path overrides
  mcp_server.py          # FastMCP `dfg-lab` introspection server
  data/                  # Dataset download/synthetic/MP4 prep & clip-split loaders
  engine/                # AMP bf16 trainer & streaming tiled video inferencer
  eval/                  # PSNR/SSIM/LPIPS/flicker metrics, profiler, flow/grid/Pareto visualizers
  losses/                # Charbonnier, Laplacian pyramid, LPIPS, and VGG Gram-matrix style losses
  models/                # FLAVRNet, IFNet, EMAVFINet, FILMNet + shared grid warping & padding
  video/                 # FFmpeg/ffprobe streaming reader & writer (audio atempo support)
tests/                   # Comprehensive unit, GPU smoke, video/eval, and CLI/Gradio E2E tests
```

## Verification

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -v
```
