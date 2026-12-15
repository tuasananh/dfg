# Deep Frame Generation (`dfg`)

4× slow-motion video frame interpolation (VFI) suite comparing three capacity-matched deep architectures (`9.99M–11.35M` parameters) across 2-frame (`[I_0, I_1]`) and 4-frame (`[I_{-1}, I_0, I_1, I_2]`) temporal context windows, predicting `[I_{0.25}, I_{0.50}, I_{0.75}]` (`N_out = 4N - 3`) for every input interval, benchmarked against pretrained **Google FILM** (`34.44M`) on both **Adobe240-fps** and a self-filmed **real 120 FPS iPhone Rubik's solve**.

> **HUST SoICT Capstone (IT3190 — Introduction to Machine Learning & Data Mining)**
> - **Instructor**: Thân Quang Khoát
> - **Team**: Trần Tuấn Anh (`202416124`) · Lê Thành Trung (`202400076`) · Nguyễn Tuấn Long (`202416269`)

---

## Final Verified Benchmark Results

### 1. Unified 20-Clip Adobe240 Test Benchmark (Strides 4 / 8 / 12)
Balanced clip-level evaluation (`10` evenly-spaced windows × all `20` unseen test clips = `200` intervals / `600` interpolated frames per stride; zero clip overlap with `93` train / `20` val clips):

| Model | Params (M) | Stride 4 (60→240 FPS)<br>PSNR ↑ / SSIM ↑ / LPIPS ↓ / Flicker ↓ | Stride 8 (30→120 FPS)<br>PSNR ↑ / SSIM ↑ / LPIPS ↓ / Flicker ↓ | Stride 12 (20→80 FPS)<br>PSNR ↑ / SSIM ↑ / LPIPS ↓ / Flicker ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **IFNet (`K=4`)** | `11.35` | **34.48** / **0.9509** / 0.0810 / **0.0120** | **30.04** / **0.8921** / 0.1163 / **0.0196** | **26.40** / **0.8028** / 0.1590 / **0.0286** |
| **IFNet (`K=4`) + VGG Style FT (3 ep)** | `11.35` | 34.06 / 0.9478 / 0.0817 / 0.0125 | 29.52 / 0.8863 / 0.1158 / 0.0205 | 25.81 / 0.7913 / 0.1575 / 0.0301 |
| **IFNet (`K=2`)** | `10.96` | 33.99 / 0.9421 / 0.0826 / 0.0129 | 28.63 / 0.8584 / 0.1253 / 0.0221 | 25.36 / 0.7682 / 0.1699 / 0.0315 |
| **FLAVR (`K=4`)** | `9.99` | 33.39 / 0.9330 / 0.1009 / 0.0139 | 27.80 / 0.8254 / 0.1748 / 0.0252 | 24.83 / 0.7328 / 0.2340 / 0.0344 |
| **EMA-VFI (`K=4`)** | `10.96` | 33.07 / 0.9325 / 0.0933 / 0.0140 | 27.72 / 0.8345 / 0.1481 / 0.0243 | 24.54 / 0.7374 / 0.2008 / 0.0341 |
| *Google FILM (Pretrained, Vimeo-90K)* | *34.44* | *33.96 / 0.9479 / **0.0791** / 0.0127* | *29.19 / 0.8729 / **0.1142** / 0.0212* | *25.82 / 0.7841 / **0.1528** / 0.0306* |

### 2. Hardware Efficiency Profile at 720p HD (`720×1280`, RTX 4080 Laptop 12 GB)
Measured with `AMP bfloat16` for `dfg` models and native `fp16` for TorchScript `FILM`:

| Model | Context `K` | Params (M) | GMACs (720p) | Latency / Interval (ms) ↓ | 4× Output FPS ↑ | Peak VRAM (MB) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **IFNet (`K=4`)** | `4` | `11.35` | `1137.4` | `307.39` | `13.0` | `2693.0` |
| **IFNet (`K=2`)** | `2` | `10.96` | `958.1` | **`243.40`** | **`16.4`** | `2354.1` |
| **FLAVR (`K=4`)** | `4` | `9.99` | `2978.6` | `534.85` | `7.5` | `5889.0` |
| **EMA-VFI (`K=4`)** | `4` | `10.96` | `1812.0` | `640.27` | `6.2` | `2963.6` |
| *Google FILM (Pretrained)* | *2* | *34.44* | *N/A* | *728.05* | *5.5* | ***1506.3*** |

### 3. Out-of-Domain Real 120 FPS iPhone Rubik's Solve (`30→120 FPS`, 405 Real GT Frames)
Self-filmed 120 FPS iPhone 11 Pro speed-cubing clip (`541` native frames, `75%` dropped to `136` 30 FPS input frames, then reconstructed 4× and scored directly against the `405` dropped camera frames):

| Model / Configuration | PSNR (dB) ↑ | SSIM ↑ | LPIPS (VGG) ↓ | Temporal Flicker ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **IFNet (`K=4`, Static Anti-Bleed Gate ON)** | **33.09** | **0.9083** | 0.2074 | 0.01020 |
| **IFNet (`K=4`, Raw / Gate OFF)** | 32.52 | 0.8976 | 0.2158 | 0.01038 |
| **IFNet (`K=4`) + VGG Style FT (Gate ON)** | 32.72 | 0.9043 | 0.2070 | 0.01050 |
| **IFNet (`K=2`, Gate ON)** | 32.81 | 0.9080 | 0.2088 | 0.01022 |
| **FLAVR (`K=4`)** | 33.07 | 0.9074 | 0.2099 | 0.01010 |
| **EMA-VFI (`K=4`)** | 32.68 | 0.8998 | 0.2122 | 0.01036 |
| *Google FILM (Pretrained, 34.44M)* | ***33.63*** | *0.9065* | ***0.2052*** | ***0.00971*** |

**Key Takeaways**:
- **Pareto Leader**: `IFNet (K=4)` delivers the highest Adobe240 PSNR across all motion regimes (`30.04 dB` at Stride 8, `+2.24 dB` over FLAVR, `+0.85 dB` over 34.4M FILM) while running **2.4× faster than FILM** and **1.7× faster than FLAVR** at 720p HD (`13.0 FPS`, `2.69 GB VRAM`).
- **Context Window (`K=2 → K=4`)**: Adding `I_{-1}` and `I_2` costs only `+3.6%` parameters (`10.96M → 11.35M`) yet boosts Stride-8 PSNR by **`+1.41 dB`** (`+2.6` to `+3.0 dB` on the hardest action clips) — the decisive step that overtakes Google FILM.
- **Perception–Distortion Tradeoff**: 3-epoch VGG-16 Gram Style fine-tuning (`λ_style=40`) noticeably sharpens fast-moving objects (improving LPIPS at Stride 8 & 12) at a `-0.52 dB` PSNR cost (`29.52 dB`, still ahead of FILM).
- **Real-World OOD Proof**: Enabling the Shadow-Aware Static-Background Anti-Bleed Gate yields **`+0.57 dB` PSNR** (`32.52 → 33.09 dB`) and the **highest SSIM across all 7 models (`0.9083`)** on real 120 FPS iPhone footage while locking stationary keyboard legends cleanly.

---

## Architecture Matrix (`9.86M–11.35M` Parameters)

| Architecture | Paradigm | `K=2` Params | `K=4` Params | Training Configs |
| :--- | :--- | :---: | :---: | :--- |
| **`flavr`** (`FLAVRNet`) | Flow-free `(2+1)D` spatiotemporal 3D U-Net | `9.859M` | `9.988M` | `configs/experiments/flavr_k{2,4}.yaml` |
| **`ifnet`** (`IFNet`) | 4-scale coarse-to-fine optical flow + backward warp + occlusion mask + `RefineUNet` | `10.958M` | `11.347M` | `configs/experiments/ifnet_k{2,4}.yaml` |
| **`emavfi`** (`EMAVFINet`) | Hybrid CNN + `8×8` shifted-window cross-frame attention Transformer | `10.897M` | `10.963M` | `configs/experiments/emavfi_k{2,4}.yaml` |

### Shared Engineering Guarantees
- **Standardized Tensor Contract**: Inputs are `(B, K, 3, H, W)` normalized to `[0, 1]` (`K ∈ {2, 4}`); `predict_interval()` yields `(B, 3, 3, H, W)` for `(0.25, 0.50, 0.75)` and `predict_at_t()` yields `(B, 1, 3, H, W)`.
- **Spatial Alignment**: Arbitrary resolutions are padded with `pad_to_multiple(..., multiple=64)` (`128` for `FILMNet`) and cropped with `unpad()` via [`src/dfg/models/base.py`](src/dfg/models/base.py).
- **Zero Split Leakage**: Datasets partition strictly by clip directory (`clip_id`) in `manifest.json`.
- **Composite Loss (`float32`)**: Charbonnier (`weight=1.0`, `eps=1e-3`) + 4-level Laplacian pyramid (`weight=0.5`) + VGG LPIPS (`weight=0.12` in multi-stride configs) + optional VGG-16 Gram-matrix style loss (`style_weight=40.0`).
- **Pretrained `FILM` Backend (`film`)**: Built-in `FILMNet` adapter ([`src/dfg/models/film.py`](src/dfg/models/film.py)) supporting `--checkpoint film` (`film-fp16` / `film-fp32`, auto-cached from HuggingFace) with recursive `t=0.5` bisection.
- **Streaming Video I/O & Inference**: Constant-memory FFmpeg subprocess pipes (`yuv420p` / `libx264`), `768`-pixel raised-cosine spatial tiling, shadow-aware static-background anti-bleed gating, optional `0.25×` audio slowdown (`atempo=0.5,atempo=0.5`), and `0.5 MAD + 0.5 EMD` hard scene-cut protection.

---

## Quickstart & Live Defense Demo

### 1. Environment Setup
System dependencies: Python 3.12 (`<3.13`), `uv`, `ffmpeg` (with `ffprobe`), and NVIDIA CUDA drivers for GPU acceleration.

```bash
uv sync
uv run dfg version
```

### 2. Launch Interactive Gradio Studio (Live Defense Demo)
Launch the Gradio 6 app with **Single Model 4× Slow-Mo** (with optional HSV optical flow preview & live telemetry) and **Architecture Race (FLAVR vs IFNet vs EMA-VFI)**:

```bash
uv run dfg demo --checkpoint runs/ifnet_k4_multistride/best_psnr.pt --port 7860
```

Measured wall-clock runtime on RTX 4080 Laptop (`IFNet K=4`, `bfloat16`):
- `results/capstone_demo/inputs/demo1_truck_rigid_30fps.mp4` (`1280×720`, `45 → 177` frames): **~20 s** (4× video only) / **~41 s** (with HSV flow video), `2.74 GB` peak VRAM.
- `results/capstone_demo/demo5_rubiks120_input_30fps.mp4` (`960×540`, `136 → 541` frames): **~28 s** (4× video only), `1.58 GB` peak VRAM.

### 3. Render 4× Slow-Motion Videos via CLI

```bash
# Trained IFNet (K=4) checkpoint with HSV optical flow export & slowed audio
uv run dfg slowmo input.mp4 output_4x.mp4 \
  --checkpoint runs/ifnet_k4_multistride/best_psnr.pt \
  --tile-size auto \
  --slow-audio \
  --flow-out output_flow.mp4

# Pretrained Google FILM reference (auto-cached on first run)
uv run dfg slowmo input.mp4 output_film_4x.mp4 \
  --checkpoint film \
  --tile-size auto
```

### 4. Prepare Data, Train & Evaluate

```bash
# Synthetic smoke benchmark or real 240 FPS dataset
uv run dfg prepare-synthetic --out-dir data/synthetic_smoke
uv run dfg prepare-dataset adobe240 --out-dir data/adobe240

# Train (auto-resumes from <output_dir>/last.pt if interrupted; pass --fresh to restart)
uv run dfg train configs/experiments/ifnet_k4.yaml \
  --manifest data/adobe240/manifest.json \
  --epochs 15 \
  --output-dir runs/ifnet_k4_multistride

# Evaluate & compare multiple checkpoints
uv run dfg eval runs/ifnet_k4_multistride/best_psnr.pt --split test --out-json results/ifnet_k4.json
uv run dfg compare --runs-dir runs --manifest data/adobe240/manifest.json --out-dir results/compare
```

---

## Capstone Deliverables & Presentation Deck

- **Vietnamese Technical Report (XeLaTeX)**: [`docs/report/main.tex`](docs/report/main.tex) (`chap1.tex`–`chap6.tex`, `refs.tex`, high-DPI figures in `docs/report/images/`). Compile with `cd docs/report && latexmk -xelatex main.tex`.
- **9 Reusable Real-Frame Method & Architecture Figures (300 DPI)**: Saved in `docs/report/images/method_01..09.png` via [`scripts/generate_method_figures.py`](scripts/generate_method_figures.py) (extracted directly from real self-filmed 120 FPS Rubik's / Adobe240 frames and intermediate `IFNet` / `VGG-16` tensors).
- **HUST-Branded PowerPoint Defense Deck (30 visual-first main slides + 6 Q&A Theory Backup Slides `A1`–`A6` after Thank-You, Beamer-style instant Appear click-to-show, zero transitions/fade & 5 embedded MP4 videos)**: Generated locally to `docs/slides/dfg_defense_slides.pptx` (gitignored because of embedded H.264 video size) via [`scripts/build_defense_slides.py`](scripts/build_defense_slides.py):
  ```bash
  uv run python scripts/generate_method_figures.py
  uv run --with python-pptx python scripts/build_defense_slides.py
  ```
- **Timed 11-Minute Speaker Script & Top-12 Q&A Guide**: [`docs/slides/DEFENSE_QA_GUIDE.md`](docs/slides/DEFENSE_QA_GUIDE.md).

---

## Repository Layout

```text
configs/                 # Base YAML, smoke YAML, and 6 experiment configs (flavr/ifnet/emavfi x k2/k4)
docs/
  report/                # XeLaTeX Vietnamese capstone report & high-DPI benchmark figures
  slides/                # HUST slide backgrounds, Q&A speaker guide, and generated 30+6 slide PPTX deck
scripts/                 # Unified capstone benchmarking, figure plotting, and demo rendering scripts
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
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
```
