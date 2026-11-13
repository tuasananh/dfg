---
name: vfi-architecture-contracts
description: >-
  Enforces standardized VFI model interfaces, coordinate warping math, and tensor shape contracts.
  Use when implementing, modifying, or reviewing VFI models (FLAVRNet, IFNet, EMAVFINet),
  warping grids, timestep embeddings, or tensor shape contracts in dfg.
---

# VFI Architecture Contracts

Follow this checklist whenever creating or auditing models in `src/dfg/models/`.

## 1. Shared Base Interface (`src/dfg/models/base.py`)
- Every model inherits `BaseFrameGenerator` and accepts `context_frames ∈ {2, 4}`.
- Return `ModelOutput(frames=..., flows=..., masks=...)` where:
  - `frames`: `(B, N, 3, H, W)` (`N=3` for `predict_interval`, `N=1` for `predict_at_t`).
  - `flows` (when applicable, e.g., `IFNet`): `(B, N, 4, H, W)` packed as `[flow_t0_dx, flow_t0_dy, flow_t1_dx, flow_t1_dy]`.
  - `masks` (when applicable): `(B, N, 1, H, W)` in `[0, 1]`.
- Always apply anchor residual skipping grounded in `I_0` and `I_1` (`(1 - t) * I_0 + t * I_1` for `FLAVRNet` / `EMAVFINet`, or flow-warped blend `mask * W(I_0) + (1 - mask) * W(I_1)` for `IFNet`), where `I_0 = anchors[:, 0]` for `K=2` or `anchors[:, 1]` for `K=4`, and `I_1 = anchors[:, 1]` for `K=2` or `anchors[:, 2]` for `K=4`.

## 2. Warping & Coordinate Normalization
- Use `backward_warp(src, flow)` from `dfg.models.base`.
- Verify `align_corners=True` matches pixel-offset scaling in float32 (or higher):
  - `dx_norm = flow[:, 0] / ((W - 1) / 2.0)` if `W > 1` else `0`
  - `dy_norm = flow[:, 1] / ((H - 1) / 2.0)` if `H > 1` else `0`
- Never mix `align_corners=False` with `(W - 1) / 2.0`, and never quantize sampling grids to `bf16`/`fp16`.

## 3. Windowed Attention & 3D Convs
- `EMAVFINet` window size is `8` at `H/4` and `H/8`; verify `H % 64 == 0` and `W % 64 == 0` via `pad_to_multiple(..., 64)`.
- Verify `encode_context(anchors)` caching produces numerically matching outputs to uncached calls.

## 4. Verification Before Commit
Run:
```bash
uv run pytest tests/test_models.py -v
uv run ruff check src/dfg/models tests/test_models.py
```
Verify parameter count of all 6 `{flavr, ifnet, emavfi} × {2, 4}` configurations sits inside `8.5M–12.0M`.
