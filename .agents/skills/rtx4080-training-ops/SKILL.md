---
name: rtx4080-training-ops
description: >-
  Provides AMP bf16 sizing, memory safety, and smoke-validation runbooks for 12 GB VRAM training.
  Use when configuring, launching, profiling, or debugging training runs on the local
  NVIDIA RTX 4080 Laptop GPU (12 GB VRAM) or inspecting TensorBoard outputs.
---

# RTX 4080 (12 GB VRAM) Training Operations

## Hardware & Precision Defaults
- Primary precision: `torch.amp.autocast("cuda", dtype=torch.bfloat16)`.
- Compute `PerceptualLoss` (LPIPS/VGG) in `float32` to avoid half-precision variance drift.
- Keep batch size conservative (`4` for FLAVR/EMA-VFI, `4–8` for IFNet) and scale effective batch via `grad_accum_steps`.

## Pre-Run Check
Check free VRAM and model profile before launching long runs (prefer `dfg-lab` MCP tools `inspect_gpu_status` and `inspect_model_profile`, or CLI):
```bash
uv run python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"
```

## Smoke Validation Workflow
1. Generate offline synthetic fixture if needed:
   `uv run dfg prepare-synthetic --out data/synthetic_smoke`
2. Run smoke training:
   `uv run dfg train --config configs/smoke.yaml`
3. Verify TensorBoard event files exist and loss decreases cleanly without `NaN`/`Inf`.

## Memory Safety Rules
- Always `.detach().cpu()` tensors before logging images/scalars to TensorBoard so autograd graphs are never retained across steps.
- When resuming from `--resume`, verify optimizer state, LR scheduler step, and `best_psnr` restore accurately.
