# Deep Frame Generation (`dfg`) — Workspace Agent Rules

These rules apply to every coding and review agent operating inside `/home/tuasananh/repos/dfg`.

## Core Engineering & Tensor Invariants
1. **Standardized Frame Window Contract**:
   - Input `anchors`: `torch.Tensor` of shape `(B, K, 3, H, W)`, float32/bfloat16 normalized to `[0, 1]`, where `K ∈ {2, 4}`.
     - `K=2`: `[I_0, I_1]`
     - `K=4`: `[I_{-1}, I_0, I_1, I_2]`
   - Target / 4x Output `frames`: `torch.Tensor` of shape `(B, 3, 3, H, W)` representing `[I_{0.25}, I_{0.50}, I_{0.75}]` inside `[I_0, I_1]`.
   - `predict_interval(anchors, timesteps=(0.25, 0.50, 0.75))` returns `ModelOutput.frames` of shape `(B, 3, 3, H, W)`.
   - `predict_at_t(anchors, t)` returns `ModelOutput.frames` of shape `(B, 1, 3, H, W)` for scalar/batch `t`.
2. **Global Alignment Multiple (`64`)**:
   - Always pad arbitrary spatial inputs with `pad_to_multiple(x, multiple=64)` before passing through `FLAVRNet`, `IFNet`, or `EMAVFINet`, and crop back with `unpad(out, orig_hw)`. This guarantees compatibility across 4 U-Net downsampling stages (`H/16`) and `8×8` Transformer windows at `H/8`.
3. **Capacity Parity & Hardware Budget (RTX 4080 12 GB)**:
   - Keep all 3 architectures (`flavr`, `ifnet`, `emavfi`) capacity-matched within **8.5M–12.0M parameters**.
   - Never add full-resolution global self-attention (`H × W` quadratic attention); attention is restricted to `8×8` local/shifted windows at `H/4` and `H/8`.
   - Use `torch.amp.autocast("cuda", dtype=torch.bfloat16)` during training/inference; cast `LPIPS` inputs explicitly to `float32`.
4. **No Logic Duplication**:
   - Reuse shared helpers from `dfg.models.base` (`backward_warp`, `TimestepEmbedding`, `pad_to_multiple`, `unpad`), `dfg.config`, and `dfg.video.ffmpeg_io`. Never duplicate grid normalization or subprocess piping across files.
5. **Data Leakage Prevention**:
   - Train/val/test splits MUST be partitioned strictly at the **clip/sequence directory level** (`clip_id`). Never sample overlapping windows from the same sequence across splits.

## Git & Stage Review Discipline
- Make clean, scoped, atomic git commits freely inside each stage (`feat(...)`, `fix(...)`, `test(...)`, `chore(...)`, `docs(...)`).
- Never commit `.venv/`, `data/`, `runs/`, `checkpoints/`, `results/`, or generated `.mp4`/`.png` artifacts.
- Before concluding any stage or reporting fixes, run `uv run pytest` (targeted + regression) and `uv run ruff check src tests`.
