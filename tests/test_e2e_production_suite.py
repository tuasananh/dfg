"""Opaque-box Dual-Track 4-Tier E2E test suite for dfg 4x slow-motion production contracts."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from dfg.app import (
    _NO_CHECKPOINT_LABEL,
    DemoSessionManager,
    build_demo,
    create_demo_sample_video,
    discover_checkpoint_choices,
    format_eta,
    inspect_checkpoint_for_ui,
    run_architecture_race,
    run_single_slowmo,
)
from dfg.cli import app
from dfg.config import DataConfig, LossConfig, load_config
from dfg.data.dataset import HighFPSSequenceDataset
from dfg.data.prepare import build_manifest_from_clips, generate_synthetic_dataset
from dfg.engine import (
    InterpolationResult,
    Trainer,
    VideoSlowMoInferencer,
    compute_tile_grid,
    estimate_total_frames,
    estimate_total_intervals,
    release_model,
    train_from_config,
)
from dfg.engine.inferencer import resolve_effective_tile_size
from dfg.eval import evaluate_checkpoint, render_comparison_grid_video, render_flow_video
from dfg.losses import CompositeLoss
from dfg.models import build_model, count_parameters
from dfg.models.base import BaseFrameGenerator, ModelOutput, backward_warp, pad_to_multiple, unpad
from dfg.video import VideoFrameWriter, probe_video

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TEST_VIDEO_PATH = _REPO_ROOT / "test_video.mp4"
_ADOBE240_MANIFEST = _REPO_ROOT / "data" / "adobe240" / "manifest.json"
_BASELINE_RUN_DIR = _REPO_ROOT / "runs" / "ifnet_k4_adobe240"

_STRICT_E2E = os.environ.get("DFG_E2E_STRICT", "").strip() == "1"
_RUN_HEAVY_GPU = os.environ.get("DFG_RUN_HEAVY_GPU_E2E", "").strip() == "1"
_RUN_M3_DELIVERY = os.environ.get("DFG_RUN_M3_DELIVERY_E2E", "").strip() == "1"


def xfail_pending_m1(reason: str) -> pytest.MarkDecorator:
    """Mark M1-pending specs xfail unless DFG_E2E_STRICT=1 is active."""
    return pytest.mark.xfail(not _STRICT_E2E, reason=f"Pending M1: {reason}", strict=False)


def xfail_pending_m2(reason: str) -> pytest.MarkDecorator:
    """Mark M2-pending specs xfail unless DFG_E2E_STRICT=1 is active."""
    return pytest.mark.xfail(not _STRICT_E2E, reason=f"Pending M2: {reason}", strict=False)


requires_heavy_gpu = pytest.mark.skipif(
    not _RUN_HEAVY_GPU,
    reason="Skipped during GPU contention; set DFG_RUN_HEAVY_GPU_E2E=1 to run 1080p/384p CUDA E2E tests.",
)
requires_m3_delivery = pytest.mark.skipif(
    not _RUN_M3_DELIVERY,
    reason="Skipped until M3 training/delivery completes; set DFG_RUN_M3_DELIVERY_E2E=1 to verify.",
)


class _LinearBlendToyModel(BaseFrameGenerator):
    """Lightweight deterministic linear-blend generator for CPU OOM-fallback & scene-cut tests."""

    def __init__(self, context_frames: int = 4) -> None:
        super().__init__(context_frames=context_frames, base_channels=None)
        self.anchor_param = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        _ = cached_context
        idx0 = 0 if self.context_frames == 2 else 1
        i0 = padded_anchors[:, idx0]
        i1 = padded_anchors[:, idx0 + 1]
        alpha = t.view(-1, 1, 1, 1).to(dtype=i0.dtype, device=i0.device)
        return ModelOutput(frames=((1.0 - alpha) * i0 + alpha * i1).unsqueeze(1))


def _force_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any CLI or helper path from touching CUDA during CPU-safe tests."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float = 24.0) -> None:
    h, w = frames[0].shape[:2]
    with VideoFrameWriter(path, width=w, height=h, fps=fps, crf=18) as writer:
        for frame in frames:
            writer.write_frame(frame)


def _make_motion_frames(n: int = 6, h: int = 64, w: int = 64) -> list[np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames: list[np.ndarray] = []
    for t in range(n):
        cx = 12.0 + 5.0 * t
        cy = 0.5 * h + 8.0 * math.sin(0.5 * t)
        dist = np.hypot(xx - cx, yy - cy)
        bg = np.stack(
            [
                np.clip(0.15 + 0.5 * (xx / max(1, w - 1)), 0.0, 1.0),
                np.clip(0.20 + 0.5 * (yy / max(1, h - 1)), 0.0, 1.0),
                np.full_like(xx, 0.30),
            ],
            axis=-1,
        )
        fg = np.array([0.90, 0.25, 0.15], dtype=np.float32).reshape(1, 1, 3)
        img = np.where((dist < max(6.0, min(h, w) * 0.22))[..., None], fg, bg)
        frames.append(np.rint(img * 255.0).astype(np.uint8))
    return frames


def _d4_variants(tensor_chw: torch.Tensor) -> list[tuple[int, bool, torch.Tensor]]:
    """Return all 8 dihedral D4 spatial transforms (rot90 k=0..3 x hflip False/True)."""
    variants: list[tuple[int, bool, torch.Tensor]] = []
    for k in range(4):
        rotated = torch.rot90(tensor_chw, k=k, dims=(-2, -1))
        variants.append((k, False, rotated))
        variants.append((k, True, torch.flip(rotated, dims=[-1])))
    return variants


def _make_asymmetric_d4_manifest(
    root_dir: Path,
    *,
    num_train: int = 1,
    num_val: int = 1,
    num_frames: int = 17,
    height: int = 64,
    width: int = 64,
) -> Path:
    """Create lossless PNG clips whose R/G ramps uniquely identify every D4 spatial transform."""
    clips_root = root_dir / "clips"
    x_ramp = np.linspace(0.05, 0.95, width, dtype=np.float32)[None, :]
    y_ramp = np.linspace(0.05, 0.95, height, dtype=np.float32)[:, None]
    r_plane = np.broadcast_to(x_ramp, (height, width)).copy()
    g_plane = np.broadcast_to(y_ramp, (height, width)).copy()

    splits: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for split_name, count in (("train", num_train), ("val", num_val)):
        for idx in range(count):
            clip_dir = clips_root / f"{split_name}_{idx:03d}"
            clip_dir.mkdir(parents=True, exist_ok=True)
            for t_idx in range(num_frames):
                b_plane = np.full((height, width), 0.15, dtype=np.float32)
                b_plane[: height // 4, : width // 4] = 0.90
                b_plane[: height // 4, (3 * width) // 4 :] = 0.60
                b_plane[(3 * height) // 4 :, : width // 4] = 0.30
                b_plane[(3 * height) // 4 :, (3 * width) // 4 :] = 0.05
                b_plane[
                    height // 4 : (3 * height) // 4,
                    width // 4 : (3 * width) // 4,
                ] = 0.10 + 0.70 * (t_idx / max(1, num_frames - 1))
                rgb = np.stack([r_plane, g_plane, b_plane], axis=-1)
                uint8_rgb = np.rint(rgb * 255.0).astype(np.uint8)
                cv2.imwrite(
                    str(clip_dir / f"frame_{t_idx:05d}.png"),
                    cv2.cvtColor(uint8_rgb, cv2.COLOR_RGB2BGR),
                )
            splits[split_name].append(clip_dir)

    return build_manifest_from_clips(splits, root_dir / "manifest.json", root_dir=root_dir)


def _find_checkpoint_in_run(run_dir: Path) -> Path | None:
    for name in ("best_psnr.pt", "best_lpips.pt", "last.pt"):
        candidate = run_dir / name
        if candidate.is_file():
            return candidate
    return None


# =============================================================================
# Tier 1 — Feature Coverage (Happy-Path & Equivalence Classes)
# =============================================================================


@pytest.mark.parametrize("arch", ["flavr", "ifnet", "emavfi"])
@pytest.mark.parametrize("context_frames", [2, 4])
def test_t1_1_capacity_parity_pad64_and_base_model_contracts(
    arch: str, context_frames: int
) -> None:
    """T1.1 (F1, F3, F4): All 6 {arch} x {K} param budgets, pad_to_multiple(64), FLAVR/IFNet contracts."""
    torch.manual_seed(11)
    model = build_model(arch=arch, context_frames=context_frames).to("cpu")
    params = count_parameters(model)
    assert 8_500_000 <= params <= 12_000_000, f"{arch} K={context_frames} params={params}"

    # pad_to_multiple(..., 64) / unpad exact round-trip including 1080p shapes.
    x_4d = torch.rand(1, 3, 100, 130)
    p_4d, hw_4d = pad_to_multiple(x_4d, multiple=64)
    assert p_4d.shape == (1, 3, 128, 192)
    assert torch.equal(unpad(p_4d, hw_4d), x_4d)

    p_1080p, hw_1080p = pad_to_multiple(torch.empty(1, 2, 3, 1080, 1920), multiple=64)
    assert p_1080p.shape == (1, 2, 3, 1088, 1920)
    assert hw_1080p == (1080, 1920)

    anchors = torch.rand(2, context_frames, 3, 72, 88)
    out = model.predict_interval(anchors, timesteps=(0.25, 0.50, 0.75))
    assert out.frames.shape == (2, 3, 3, 72, 88)
    assert torch.isfinite(out.frames).all()

    padded, _ = pad_to_multiple(anchors, multiple=64)
    ctx = model.encode_context(padded)
    t_batch = torch.tensor([0.25, 0.75])
    out_uncached = model.predict_at_t(anchors, t_batch)
    out_cached = model.predict_at_t(anchors, t_batch, cached_context=ctx)
    assert torch.allclose(out_uncached.frames, out_cached.frames, atol=1e-5)

    if arch == "flavr":
        assert model.supports_flow is False
        assert model.supports_arbitrary_t is False
        assert out.flows is None and out.masks is None
        custom_out = model.predict_interval(anchors, timesteps=(0.2, 0.8))
        assert custom_out.frames.shape == (2, 2, 3, 72, 88)
        assert torch.isfinite(custom_out.frames).all()
    elif arch == "ifnet":
        assert model.supports_flow is True
        assert model.supports_arbitrary_t is True
        assert out.flows is not None and out.flows.shape == (2, 3, 4, 72, 88)
        assert out.masks is not None and out.masks.shape == (2, 3, 1, 72, 88)
        assert 0.0 <= float(out.masks.detach().min()) <= float(out.masks.detach().max()) <= 1.0

    # backward_warp exact float32 & bf16 shift invariance.
    ramp = torch.linspace(0.0, 1.0, 64 * 64, dtype=torch.bfloat16).view(1, 1, 64, 64)
    warped = backward_warp(ramp, torch.zeros(1, 2, 64, 64, dtype=torch.bfloat16))
    assert warped.dtype == torch.bfloat16
    assert torch.allclose(warped, ramp, atol=1e-5)


@pytest.mark.parametrize("context_frames", [2, 4])
def test_t1_2_emavfi_flow_and_warp_contract(context_frames: int) -> None:
    """T1.2 (F2, F4): Upgraded EMAVFINet exposes optical flow, masks in [0,1], cache parity, finite grads."""
    torch.manual_seed(17)
    model = build_model(arch="emavfi", context_frames=context_frames).to("cpu")
    assert model.supports_flow is True
    assert model.supports_arbitrary_t is True
    assert 8_500_000 <= count_parameters(model) <= 12_000_000

    anchors = torch.rand(2, context_frames, 3, 80, 96)
    out_interval = model.predict_interval(anchors, timesteps=(0.25, 0.50, 0.75))
    assert out_interval.frames.shape == (2, 3, 3, 80, 96)
    assert out_interval.flows is not None and out_interval.flows.shape == (2, 3, 4, 80, 96)
    assert out_interval.masks is not None and out_interval.masks.shape == (2, 3, 1, 80, 96)
    assert torch.isfinite(out_interval.frames).all()
    assert torch.isfinite(out_interval.flows).all()
    assert (
        0.0
        <= float(out_interval.masks.detach().min())
        <= float(out_interval.masks.detach().max())
        <= 1.0
    )

    out_t25 = model.predict_at_t(anchors, 0.25)
    assert out_t25.frames.shape == (2, 1, 3, 80, 96)
    assert out_t25.flows is not None and out_t25.flows.shape == (2, 1, 4, 80, 96)
    assert out_t25.masks is not None and out_t25.masks.shape == (2, 1, 1, 80, 96)
    assert torch.allclose(out_interval.frames[:, 0:1], out_t25.frames, atol=1e-5)

    padded, _ = pad_to_multiple(anchors, multiple=64)
    ctx = model.encode_context(padded)
    out_cached = model.predict_at_t(anchors, torch.tensor([0.25, 0.75]), cached_context=ctx)
    out_uncached = model.predict_at_t(anchors, torch.tensor([0.25, 0.75]))
    assert torch.allclose(out_cached.frames, out_uncached.frames, atol=1e-5)

    model.zero_grad(set_to_none=True)
    loss = model.predict_interval(anchors).frames.square().mean()
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


def test_t1_3_multistride_4_8_12_16_dataset_sampling(tmp_path: Path) -> None:
    """T1.3 (F6): Multi-stride [4, 8, 12, 16] dataset covers all 4 strides with valid tensor shapes."""
    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "synth_ms",
        num_train=1,
        num_val=1,
        num_test=1,
        num_frames=55,
        height=64,
        width=64,
        seed=23,
    )
    strides = (4, 8, 12, 16)
    single_lens = [
        len(
            HighFPSSequenceDataset(
                manifest,
                split="train",
                context_frames=4,
                temporal_stride=s,
                patch_size=64,
                augment=False,
            )
        )
        for s in strides
    ]
    assert all(cnt > 0 for cnt in single_lens)

    ds_ms = HighFPSSequenceDataset(
        manifest,
        split="train",
        context_frames=4,
        temporal_strides=strides,
        patch_size=64,
        augment=False,
    )
    assert ds_ms.temporal_strides == strides
    assert len(ds_ms) == sum(single_lens)

    # Probe the first sample of each stride's contiguous segment in the pooled index.
    offset = 0
    for seg_len in single_lens:
        sample = ds_ms[offset]
        assert sample["anchors"].shape == (4, 3, 64, 64)
        assert sample["targets"].shape == (3, 3, 64, 64)
        assert sample["anchors"].dtype == torch.float32
        assert sample["targets"].dtype == torch.float32
        assert 0.0 <= float(sample["anchors"].min()) <= float(sample["anchors"].max()) <= 1.0
        assert 0.0 <= float(sample["targets"].min()) <= float(sample["targets"].max()) <= 1.0
        offset += seg_len


def test_t1_4_d4_rot90_spatial_augmentation_consistency(tmp_path: Path) -> None:
    """T1.4 (F5): Opaque-box D4 rotation check verifies 90-deg transposed orientation & anchor/target consistency."""
    manifest = _make_asymmetric_d4_manifest(
        tmp_path / "d4_synth", num_train=1, num_val=1, num_frames=17, height=64, width=64
    )
    ds_ref = HighFPSSequenceDataset(
        manifest, split="train", context_frames=4, patch_size=64, augment=False
    )
    ds_aug = HighFPSSequenceDataset(
        manifest, split="train", context_frames=4, patch_size=64, augment=True
    )

    canonical_rg = ds_ref[0]["anchors"][0, :2]  # R=horizontal ramp, G=vertical ramp.
    variants = _d4_variants(canonical_rg)
    saw_transposed = False

    torch.manual_seed(2026)
    for _ in range(32):
        sample = ds_aug[0]
        all_frames_rg = torch.cat([sample["anchors"][:, :2], sample["targets"][:, :2]], dim=0)
        matched = [
            (k, flip, var)
            for k, flip, var in variants
            if torch.allclose(all_frames_rg[0], var, atol=1e-4)
        ]
        assert len(matched) == 1, "Augmented frame must match exactly one D4 dihedral transform"
        rot_k, _, expected_rg = matched[0]
        if rot_k in (1, 3):
            # In transposed orientation, R varies vertically (dim=-2) and is constant horizontally.
            r_chan = all_frames_rg[0, 0]
            assert float(r_chan.std(dim=-2).mean()) > 0.15
            assert float(r_chan.std(dim=-1).mean()) < 1e-4
            saw_transposed = True

        for frame_idx in range(all_frames_rg.shape[0]):
            assert torch.allclose(all_frames_rg[frame_idx], expected_rg, atol=1e-4), (
                "All K anchors and 3 targets in a sample must share the identical D4 orientation"
            )

    assert saw_transposed, (
        "Expected at least one 90-deg transposed sample across 32 augmented draws"
    )


@pytest.mark.parametrize("perceptual_weight", [0.10, 0.12, 0.15])
def test_t1_5_composite_loss_perceptual_weights_and_frozen_eval(
    perceptual_weight: float,
) -> None:
    """T1.5 (F6): CompositeLoss with LPIPS weight in [0.10, 0.15] stays frozen eval() & float32."""
    torch.manual_seed(31)
    comp = CompositeLoss(
        LossConfig(
            charbonnier_weight=1.0, laplacian_weight=0.5, perceptual_weight=perceptual_weight
        )
    ).to("cpu")
    comp.train(True)
    assert comp.perceptual is not None
    assert comp.perceptual.training is False
    assert comp.perceptual.lpips_fn.training is False
    assert all(not p.requires_grad for p in comp.perceptual.lpips_fn.parameters())

    target = torch.rand(1, 3, 3, 64, 64)
    pred = (target + 0.15 * torch.randn_like(target)).clamp(0.0, 1.0).requires_grad_(True)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        total, stats = comp(pred, target)
    total.backward()

    assert total.dtype == torch.float32
    assert math.isfinite(stats["loss/total"])
    assert stats["loss/perceptual"] > 0.0
    expected_total = (
        stats["loss/charbonnier"]
        + 0.5 * stats["loss/laplacian"]
        + perceptual_weight * stats["loss/perceptual"]
    )
    assert stats["loss/total"] == pytest.approx(expected_total, rel=1e-4)
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


@pytest.mark.parametrize(
    ("config_rel", "expected_arch"),
    [
        ("configs/experiments/ifnet_k4_multistride.yaml", "ifnet"),
        ("configs/experiments/emavfi_k4_multistride.yaml", "emavfi"),
    ],
)
def test_t1_6_multistride_experiment_configs(config_rel: str, expected_arch: str) -> None:
    """T1.6 (F6): Experiment YAML configs match R2/R4 multi-stride, patch_size=384, LPIPS & budget."""
    cfg_path = _REPO_ROOT / config_rel
    assert cfg_path.is_file(), f"Missing experiment config: {cfg_path}"
    cfg = load_config(cfg_path)
    assert cfg.model.arch == expected_arch
    assert cfg.model.context_frames == 4
    assert cfg.data.manifest_path == "data/adobe240/manifest.json"
    assert cfg.data.temporal_strides == [4, 8, 12, 16]
    assert cfg.data.patch_size == 384
    assert 0.10 <= cfg.loss.perceptual_weight <= 0.15
    assert 15 <= cfg.train.epochs <= 20
    assert cfg.train.batch_size == 4
    assert cfg.train.grad_accum_steps == 2
    assert 2000 <= cfg.train.max_train_batches <= 2500
    assert cfg.train.max_val_batches == 250
    assert cfg.train.train_all_timesteps is False


def test_t1_7_untiled_1080p_auto_tiling_resolution() -> None:
    """T1.7 (F8): 1080x1920, 1920x1080, and 720x1280 resolve untiled under tile_size='auto'."""
    assert resolve_effective_tile_size("auto", 1080, 1920) is None
    assert resolve_effective_tile_size("auto", 1920, 1080) is None
    assert resolve_effective_tile_size("auto", 720, 1280) is None
    assert resolve_effective_tile_size(768, 1080, 1920) == 768
    assert resolve_effective_tile_size(512, 1080, 1920) == 512
    assert resolve_effective_tile_size(None, 2160, 3840) is None


def test_t1_8a_cli_slowmo_4n_minus_3_frame_formula(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T1.8a (F12): dfg slowmo produces exact 4*N - 3 frames (N=6 -> 21) on CPU synthetic clip."""
    _force_cpu(monkeypatch)
    in_mp4 = tmp_path / "in_6f.mp4"
    out_mp4 = tmp_path / "out_21f.mp4"
    _write_mp4(in_mp4, _make_motion_frames(n=6, h=64, w=64), fps=24.0)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "slowmo",
            str(in_mp4),
            str(out_mp4),
            "--arch",
            "ifnet",
            "--context",
            "4",
            "--tile-size",
            "off",
        ],
    )
    assert res.exit_code == 0, res.output
    meta = probe_video(out_mp4)
    assert meta.nb_frames == 4 * 6 - 3 == 21
    assert meta.pix_fmt == "yuv420p"
    assert meta.width == 64 and meta.height == 64


def test_t1_8b_cli_eval_and_compare_temporal_stride(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T1.8b (F7): dfg eval and dfg compare accept --temporal-stride 4, 8, 12 on CPU."""
    _force_cpu(monkeypatch)
    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "ds_55",
        num_train=1,
        num_val=1,
        num_test=1,
        num_frames=55,
        height=64,
        width=64,
        seed=41,
    )
    run_dir = tmp_path / "run_ifnet"
    cfg = load_config(
        _REPO_ROOT / "configs" / "smoke.yaml",
        overrides={
            "model.arch": "ifnet",
            "model.context_frames": 4,
            "data.manifest_path": str(manifest),
            "data.patch_size": 64,
            "data.num_workers": 0,
            "loss.perceptual_weight": 0.0,
            "train.epochs": 1,
            "train.max_train_batches": 1,
            "train.max_val_batches": 1,
            "train.output_dir": str(run_dir),
        },
    )
    train_res = Trainer(cfg, device=torch.device("cpu"), eval_lpips=False).run()
    runner = CliRunner()

    eval_psnrs: dict[int, float] = {}
    for stride in (4, 8, 12):
        out_json = tmp_path / f"eval_s{stride}.json"
        res_eval = runner.invoke(
            app,
            [
                "eval",
                str(train_res.last_checkpoint),
                "--manifest",
                str(manifest),
                "--split",
                "test",
                "--temporal-stride",
                str(stride),
                "--patch-size",
                "64",
                "--max-batches",
                "1",
                "--lpips-net",
                "alex",
                "--profile-hw",
                "64",
                "64",
                "--out-json",
                str(out_json),
            ],
        )
        assert res_eval.exit_code == 0, res_eval.output
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert math.isfinite(payload["psnr"])
        eval_psnrs[stride] = float(payload["psnr"])

    cmp_dir = tmp_path / "compare_s12"
    res_cmp = runner.invoke(
        app,
        [
            "compare",
            str(train_res.last_checkpoint),
            "--manifest",
            str(manifest),
            "--split",
            "test",
            "--temporal-stride",
            "12",
            "--patch-size",
            "64",
            "--max-batches",
            "1",
            "--lpips-net",
            "alex",
            "--profile-hw",
            "64",
            "64",
            "--out-dir",
            str(cmp_dir),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    assert (cmp_dir / "benchmark_summary.csv").is_file()
    assert len(eval_psnrs) == 3


# =============================================================================
# Tier 2 — Boundary & Corner Cases
# =============================================================================


@pytest.mark.parametrize("arch", ["flavr", "ifnet", "emavfi"])
def test_t2_1_non_multiple_64_resolutions(arch: str) -> None:
    """T2.1 (F4): Non-64-multiple portrait & landscape dims preserve exact (H, W) after unpad."""
    p_port, hw_port = pad_to_multiple(torch.empty(1, 4, 3, 1080, 1920), multiple=64)
    p_land, hw_land = pad_to_multiple(torch.empty(1, 4, 3, 1920, 1080), multiple=64)
    assert p_port.shape[-2:] == (1088, 1920) and hw_port == (1080, 1920)
    assert p_land.shape[-2:] == (1920, 1088) and hw_land == (1920, 1080)

    model = build_model(arch=arch, context_frames=4).to("cpu")
    model.eval()
    with torch.no_grad():
        for h, w in ((65, 65), (73, 129), (95, 113)):
            anchors = torch.rand(1, 4, 3, h, w)
            out = model.predict_interval(anchors)
            assert out.frames.shape == (1, 3, 3, h, w)
            assert torch.isfinite(out.frames).all()


def test_t2_2_extreme_timesteps_and_invalid_inputs() -> None:
    """T2.2 (F1, F2, F3, F4): Boundary t in {0.0, 0.5, 1.0}, bool/batch rejections, invalid IFNet cache."""
    for arch in ("ifnet", "emavfi"):
        model = build_model(arch=arch, context_frames=2).to("cpu")
        model.eval()
        anchors = torch.rand(2, 2, 3, 64, 64)
        with torch.no_grad():
            for t_val in (0.0, 0.5, 1.0):
                out = model.predict_at_t(anchors, t_val)
                assert out.frames.shape == (2, 1, 3, 64, 64)
                assert torch.isfinite(out.frames).all()

        with pytest.raises(ValueError, match="bool"):
            model.predict_at_t(anchors, True)
        with pytest.raises(ValueError, match="Expected scalar or length-2"):
            model.predict_at_t(anchors, torch.tensor([0.25, 0.5, 0.75]))

    ifnet = build_model("ifnet", context_frames=2).to("cpu")
    with pytest.raises(ValueError, match="Invalid IFNet cached_context"):
        ifnet.predict_at_t(torch.rand(1, 2, 3, 64, 64), 0.5, cached_context=("bad",))

    flavr = build_model("flavr", context_frames=2).to("cpu")
    flavr.eval()
    with torch.no_grad():
        out_f = flavr.predict_interval(torch.rand(1, 2, 3, 64, 64), timesteps=(0.25, 0.5, 0.75))
        assert out_f.frames.shape == (1, 3, 3, 64, 64)
        assert torch.isfinite(out_f.frames).all()


def test_t2_3a_4k_and_1440p_auto_tiling_trigger() -> None:
    """T2.3a (F8): 4K (2160x3840) and 1440p (1440x2560) trigger multi-tile auto grids."""
    for h, w in ((2160, 3840), (1440, 2560)):
        eff = resolve_effective_tile_size("auto", h, w)
        assert eff is not None and eff >= 64
        grid = compute_tile_grid(h, w, tile_size=eff, overlap=64)
        assert len(grid) > 1


def test_t2_3b_explicit_tile_none_propagates_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    """T2.3b (F8): Explicit tile_size=None must re-raise torch.OutOfMemoryError, never silently tile."""
    _force_cpu(monkeypatch)
    model = _LinearBlendToyModel(context_frames=4)
    infer = VideoSlowMoInferencer(model, device="cpu", tile_size=None, scene_threshold=None)

    def _raise_oom(*_args: Any, **_kwargs: Any) -> ModelOutput:
        raise torch.OutOfMemoryError("Simulated OOM with explicit tile_size=None")

    monkeypatch.setattr(model, "predict_interval", _raise_oom)
    anchors = torch.rand(4, 3, 128, 128)
    with pytest.raises(torch.OutOfMemoryError):
        infer.interpolate_interval(anchors)


def test_t2_4a_invalid_stride_rejected_in_config_and_dataset(tmp_path: Path) -> None:
    """T2.4a (F6): Non-multiple-of-4 or <4 strides raise ValueError in DataConfig and dataset."""
    for bad_stride in (6, 2, 0):
        with pytest.raises(ValueError, match="temporal_stride"):
            DataConfig(temporal_stride=bad_stride).validate()
    with pytest.raises(ValueError, match="temporal_strides"):
        DataConfig(temporal_strides=[4, 6]).validate()

    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "ds_bad_stride",
        num_train=1,
        num_val=1,
        num_test=1,
        num_frames=17,
        height=64,
        width=64,
        seed=5,
    )
    with pytest.raises(ValueError, match="positive multiple of 4"):
        HighFPSSequenceDataset(manifest, split="train", temporal_stride=6, patch_size=64)
    with pytest.raises(ValueError, match="positive multiple of 4"):
        HighFPSSequenceDataset(manifest, split="train", temporal_stride=2, patch_size=64)
    with pytest.raises(ValueError, match="positive multiple of 4"):
        HighFPSSequenceDataset(manifest, split="train", temporal_strides=[4, 6], patch_size=64)


def test_t2_4b_invalid_stride_rejected_in_eval_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2.4b (F7): evaluate_checkpoint and dfg eval reject invalid temporal_stride=6."""
    _force_cpu(monkeypatch)
    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "ds_eval_bad_s",
        num_train=1,
        num_val=1,
        num_test=1,
        num_frames=25,
        height=64,
        width=64,
        seed=7,
    )
    cfg = load_config(
        _REPO_ROOT / "configs" / "smoke.yaml",
        overrides={
            "model.arch": "ifnet",
            "model.context_frames": 4,
            "data.manifest_path": str(manifest),
            "data.patch_size": 64,
            "data.num_workers": 0,
            "loss.perceptual_weight": 0.0,
            "train.epochs": 1,
            "train.max_train_batches": 1,
            "train.max_val_batches": 1,
            "train.output_dir": str(tmp_path / "run_bad_s"),
        },
    )
    res = Trainer(cfg, device=torch.device("cpu"), eval_lpips=False).run()

    with pytest.raises(ValueError, match="multiple of 4"):
        evaluate_checkpoint(
            res.last_checkpoint,
            manifest_path=manifest,
            split="test",
            temporal_stride=6,
            patch_size=64,
            device="cpu",
        )

    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "eval",
            str(res.last_checkpoint),
            "--manifest",
            str(manifest),
            "--split",
            "test",
            "--temporal-stride",
            "6",
            "--patch-size",
            "64",
        ],
    )
    assert cli_res.exit_code != 0
    assert "multiple of 4" in cli_res.output.lower() or "stride" in cli_res.output.lower()


def test_t2_5_non_square_guard_short_corrupt_and_scene_cut_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2.5 (F5, F8, F12): Non-square aug preservation, short/corrupt errors, N=1/2/3 & scene cuts."""
    _force_cpu(monkeypatch)

    # (a) Non-square frames (64x128) with patch_size=None, augment=True must keep (64, 128).
    ns_manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "ds_nonsquare",
        num_train=1,
        num_val=1,
        num_test=1,
        num_frames=17,
        height=64,
        width=128,
        seed=9,
    )
    ds_ns = HighFPSSequenceDataset(
        ns_manifest, split="train", context_frames=4, patch_size=None, augment=True
    )
    for _ in range(16):
        sample = ds_ns[0]
        assert sample["anchors"].shape == (4, 3, 64, 128)
        assert sample["targets"].shape == (3, 3, 64, 128)

    # (b) Short clips (< 3*stride + 1), missing/corrupt manifest, missing/corrupt video.
    with pytest.raises(ValueError, match="No valid 4x samples"):
        HighFPSSequenceDataset(ns_manifest, split="train", context_frames=4, temporal_stride=8)
    with pytest.raises(FileNotFoundError):
        HighFPSSequenceDataset(tmp_path / "missing_manifest.json", split="train")
    corrupt_manifest = tmp_path / "corrupt.json"
    corrupt_manifest.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        HighFPSSequenceDataset(corrupt_manifest, split="train")

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"not-a-valid-mp4-stream")
    with pytest.raises(RuntimeError):
        probe_video(corrupt_mp4)
    runner = CliRunner()
    assert (
        runner.invoke(
            app, ["slowmo", str(tmp_path / "missing.mp4"), str(tmp_path / "out.mp4")]
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(app, ["slowmo", str(corrupt_mp4), str(tmp_path / "out2.mp4")]).exit_code != 0
    )

    # (c) N=1, 2, 3 boundary counts and scene-cut suppression for K=2 and K=4.
    dark = [np.full((64, 64, 3), 15 + 4 * i, dtype=np.uint8) for i in range(3)]
    bright = [np.full((64, 64, 3), 240 - 4 * i, dtype=np.uint8) for i in range(3)]
    for k in (2, 4):
        infer = VideoSlowMoInferencer(
            _LinearBlendToyModel(context_frames=k),
            device="cpu",
            tile_size=None,
            scene_threshold=0.35,
        )
        assert len(list(infer.iter_interpolated_frames(dark[:1]))) == 1
        assert len(list(infer.iter_interpolated_frames(dark[:2]))) == 5
        assert len(list(infer.iter_interpolated_frames(dark[:3]))) == 9

        stats: dict[str, int] = {}
        out_frames = list(infer.iter_interpolated_frames(dark + bright, stats=stats))
        assert stats["scene_cuts"] == 1
        assert len(out_frames) == 4 * 6 - 3 == 21
        anchor_2 = out_frames[8]
        for slot in (9, 10, 11):
            assert np.array_equal(out_frames[slot], anchor_2)


# =============================================================================
# Tier 3 — Cross-Feature Combinations
# =============================================================================


@pytest.mark.parametrize("arch", ["ifnet", "emavfi"])
def test_t3_1_pairwise_k4_multistride_rot90_bf16_compositeloss(tmp_path: Path, arch: str) -> None:
    """T3.1 (F2, F3, F5, F6): K=4 + [4,8,12,16] + rot90 + bf16 + CompositeLoss(0.12) backward."""
    manifest = _make_asymmetric_d4_manifest(
        tmp_path / f"t3_1_{arch}", num_train=1, num_val=1, num_frames=55, height=64, width=64
    )
    ds_ref = HighFPSSequenceDataset(
        manifest, split="train", context_frames=4, patch_size=64, augment=False
    )
    ds_ms = HighFPSSequenceDataset(
        manifest,
        split="train",
        context_frames=4,
        temporal_strides=[4, 8, 12, 16],
        patch_size=64,
        augment=True,
    )
    assert ds_ms.temporal_strides == (4, 8, 12, 16)

    # Confirm rot90 transposed orientation occurs while collecting a 2-sample batch.
    canonical_rg = ds_ref[0]["anchors"][0, :2]
    variants = _d4_variants(canonical_rg)
    saw_transposed = False
    torch.manual_seed(77)
    chosen_samples: list[dict[str, Any]] = []
    for draw_idx in range(32):
        sample = ds_ms[(draw_idx * 7) % len(ds_ms)]
        matched = [
            k for k, _, var in variants if torch.allclose(sample["anchors"][0, :2], var, atol=1e-4)
        ]
        assert len(matched) == 1
        if matched[0] in (1, 3):
            saw_transposed = True
        if len(chosen_samples) < 2:
            chosen_samples.append(sample)
    assert saw_transposed, "D4 rot90 orientation was not observed across 32 multi-stride draws"

    anchors = torch.stack([s["anchors"] for s in chosen_samples], dim=0)
    targets = torch.stack([s["targets"] for s in chosen_samples], dim=0)

    model = build_model(arch=arch, context_frames=4).to("cpu")
    criterion = CompositeLoss(
        LossConfig(charbonnier_weight=1.0, laplacian_weight=0.5, perceptual_weight=0.12)
    ).to("cpu")
    model.train()
    model.zero_grad(set_to_none=True)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model.predict_interval(anchors)
        loss, stats = criterion(out.frames, targets)
    loss.backward()

    assert math.isfinite(stats["loss/total"])
    assert math.isfinite(stats["loss/perceptual"]) and stats["loss/perceptual"] > 0.0
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


def test_t3_2_full_cli_pipeline_train_eval_compare_slowmo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3.2 (F6, F7, F8, F12): CLI train -> eval(stride=8) -> compare(stride=12) -> slowmo on CPU."""
    _force_cpu(monkeypatch)
    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "cli_ds",
        num_train=2,
        num_val=1,
        num_test=1,
        num_frames=49,
        height=64,
        width=64,
        seed=88,
    )
    run_dir = tmp_path / "cli_run"
    runner = CliRunner()

    res_train = runner.invoke(
        app,
        [
            "train",
            str(_REPO_ROOT / "configs" / "smoke.yaml"),
            "--manifest",
            str(manifest),
            "--output-dir",
            str(run_dir),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--patch-size",
            "64",
            "--no-lpips",
            "--no-progress",
            "--override",
            "data.num_workers=0",
            "--override",
            "train.max_train_batches=2",
            "--override",
            "train.max_val_batches=1",
        ],
    )
    assert res_train.exit_code == 0, res_train.output
    ckpt_path = run_dir / "last.pt"
    assert ckpt_path.is_file()

    eval_json = tmp_path / "eval_s8.json"
    res_eval = runner.invoke(
        app,
        [
            "eval",
            str(ckpt_path),
            "--manifest",
            str(manifest),
            "--split",
            "test",
            "--temporal-stride",
            "8",
            "--patch-size",
            "64",
            "--max-batches",
            "1",
            "--lpips-net",
            "alex",
            "--profile-hw",
            "64",
            "64",
            "--out-json",
            str(eval_json),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    assert math.isfinite(json.loads(eval_json.read_text(encoding="utf-8"))["psnr"])

    cmp_dir = tmp_path / "cmp_s12"
    res_cmp = runner.invoke(
        app,
        [
            "compare",
            str(ckpt_path),
            "--manifest",
            str(manifest),
            "--split",
            "test",
            "--temporal-stride",
            "12",
            "--patch-size",
            "64",
            "--max-batches",
            "1",
            "--lpips-net",
            "alex",
            "--profile-hw",
            "64",
            "64",
            "--out-dir",
            str(cmp_dir),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    assert (cmp_dir / "benchmark_summary.csv").is_file()
    assert (cmp_dir / "benchmark_summary.md").is_file()
    assert (cmp_dir / "quality_vs_latency.png").is_file()

    in_mp4 = tmp_path / "cli_in.mp4"
    out_mp4 = tmp_path / "cli_slowmo.mp4"
    _write_mp4(in_mp4, _make_motion_frames(n=5, h=64, w=64), fps=24.0)
    res_slowmo = runner.invoke(
        app,
        [
            "slowmo",
            str(in_mp4),
            str(out_mp4),
            "--checkpoint",
            str(ckpt_path),
            "--tile-size",
            "auto",
        ],
    )
    assert res_slowmo.exit_code == 0, res_slowmo.output
    assert probe_video(out_mp4).nb_frames == 4 * 5 - 3 == 17


def test_t3_3_inferencer_oom_to_tiled_fallback_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """T3.3 (F8): tile_size='auto' catches torch.OutOfMemoryError untiled and completes via tiled fallback."""
    _force_cpu(monkeypatch)
    # 832x832 is <= 1920*1080 (untiled under auto) yet > _AUTO_TILE_SIZE (768), forcing multi-tile fallback.
    model = _LinearBlendToyModel(context_frames=4)
    orig_predict = model.predict_interval
    seen_hw: list[tuple[int, int]] = []

    def _oom_on_untiled(
        anchors: torch.Tensor, timesteps: tuple[float, ...] = (0.25, 0.5, 0.75)
    ) -> ModelOutput:
        h, w = int(anchors.shape[-2]), int(anchors.shape[-1])
        seen_hw.append((h, w))
        if max(h, w) >= 832:
            raise torch.OutOfMemoryError("Simulated untiled 832x832 OOM")
        return orig_predict(anchors, timesteps=timesteps)

    monkeypatch.setattr(model, "predict_interval", _oom_on_untiled)

    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, 832), torch.linspace(0.0, 1.0, 832), indexing="ij"
    )
    base = torch.stack([xx, yy, 0.5 * (xx + yy)], dim=0)
    anchors = torch.stack([base * 0.2, base * 0.3, base * 0.9, base * 1.0], dim=0)

    infer_auto = VideoSlowMoInferencer(
        model, device="cpu", tile_size="auto", tile_overlap=64, scene_threshold=None
    )
    out_fallback, cut = infer_auto.interpolate_interval(anchors)
    assert cut is False
    assert out_fallback.shape == (3, 3, 832, 832)
    assert any(max(h, w) >= 832 for h, w in seen_hw), "Expected untiled attempt before fallback"
    assert any(max(h, w) < 832 for h, w in seen_hw), "Expected smaller tiled calls after OOM"

    expected_mid = 0.5 * anchors[1] + 0.5 * anchors[2]
    assert torch.allclose(out_fallback[1], expected_mid, atol=1e-4)


def test_t3_4_gradio_progress_callbacks_and_checkpoint_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3.4 (F9): Checkpoint priority, VideoSlowMoInferencer/Grid progress, Gradio single & race on CPU."""
    _force_cpu(monkeypatch)
    assert format_eta(None) == "estimating..."
    assert format_eta(65.0) == "1m 05s"

    runs_dir = tmp_path / "runs"
    run_ifnet = runs_dir / "ifnet_k2"
    run_ifnet.mkdir(parents=True)
    cfg = load_config(_REPO_ROOT / "configs" / "smoke.yaml")
    cfg.model.arch = "ifnet"
    cfg.model.context_frames = 2
    for ckpt_name in ("last.pt", "best_lpips.pt", "best_psnr.pt"):
        torch.save({"config": cfg.to_dict(), "model_state": {}}, run_ifnet / ckpt_name)

    choices = discover_checkpoint_choices(runs_dir)
    assert choices[0] == _NO_CHECKPOINT_LABEL
    i_psnr = choices.index(str(run_ifnet / "best_psnr.pt"))
    i_lpips = choices.index(str(run_ifnet / "best_lpips.pt"))
    i_last = choices.index(str(run_ifnet / "last.pt"))
    assert i_psnr < i_lpips < i_last

    arch_det, k_det, interactive, info_md = inspect_checkpoint_for_ui(run_ifnet / "best_psnr.pt")
    assert (arch_det, k_det, interactive) == ("ifnet", 2, False)
    assert "K=2" in info_md

    sample_mp4 = create_demo_sample_video(
        tmp_path / "sample.mp4", num_frames=5, height=64, width=64, fps=24.0
    )

    # Direct VideoSlowMoInferencer.interpolate_video progress callback check.
    infer_events: list[tuple[int, int | None]] = []
    infer = VideoSlowMoInferencer(
        _LinearBlendToyModel(context_frames=2), device="cpu", tile_size=None
    )
    res_vid = infer.interpolate_video(
        sample_mp4,
        tmp_path / "direct_slowmo.mp4",
        progress_callback=lambda done, total: infer_events.append((done, total)),
    )
    assert isinstance(res_vid, InterpolationResult)
    assert res_vid.output_frames == 4 * 5 - 3 == 17
    assert infer_events[0] == (0, 4)
    assert infer_events[-1] == (4, 4)

    # Direct render_comparison_grid_video progress callback check.
    grid_events: list[tuple[int, int | None]] = []
    grid_path = render_comparison_grid_video(
        {"A": sample_mp4, "B": sample_mp4},
        tmp_path / "grid.mp4",
        progress_callback=lambda done, total: grid_events.append((done, total)),
    )
    assert grid_path.is_file()
    assert grid_events[0][0] == 0
    assert grid_events[-1][0] == grid_events[-1][1] == 5

    # Gradio single & race callbacks + clean DemoSessionManager shutdown.
    demo = build_demo(workspace_dir=tmp_path / "demo_ws", runs_dir=runs_dir)
    manager = DemoSessionManager(workspace_dir=tmp_path / "sessions", max_kept_runs=2)
    try:
        single_events: list[tuple[float, str]] = []
        out_vid, flow_vid, _, single_rows = run_single_slowmo(
            str(sample_mp4),
            arch="ifnet",
            context_frames=2,
            tile_mode="off",
            render_flow=True,
            session_manager=manager,
            device="cpu",
            progress=lambda frac, desc=None: single_events.append((float(frac), str(desc or ""))),
        )
        assert Path(out_vid).is_file()
        assert flow_vid is not None and Path(flow_vid).is_file()
        assert any(r[0] == "Frames (In -> Out)" and r[1] == "5 -> 17" for r in single_rows)
        assert single_events[0][0] == 0.0 and single_events[-1][0] == 1.0
        assert [f for f, _ in single_events] == sorted(f for f, _ in single_events)
        assert any("ETA:" in d for _, d in single_events)
        assert any("HSV Flow" in d for _, d in single_events)

        race_events: list[tuple[float, str]] = []
        race_vid, race_md, race_rows = run_architecture_race(
            str(sample_mp4),
            context_frames=2,
            tile_mode="off",
            session_manager=manager,
            device="cpu",
            progress=lambda frac, desc=None: race_events.append((float(frac), str(desc or ""))),
        )
        assert Path(race_vid).is_file()
        assert probe_video(race_vid).nb_frames == 17
        assert "3-Architecture Race" in race_md
        assert [row[0] for row in race_rows] == ["FLAVR", "IFNet", "EMA-VFI"]
        assert race_events[0][0] == 0.0 and race_events[-1][0] == 1.0
        assert [f for f, _ in race_events] == sorted(f for f, _ in race_events)
        assert any("[1/3]" in d and "Total ETA:" in d for _, d in race_events)
        assert any("Comparison Grid" in d for _, d in race_events)
    finally:
        manager.close()
        demo.dfg_session_manager.close()  # type: ignore[attr-defined]


def test_t3_5_emavfi_render_flow_video_and_cli_flow_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3.5 (F2): EMAVFINet supports HSV flow video via render_flow_video and dfg slowmo --flow-out."""
    _force_cpu(monkeypatch)
    in_mp4 = tmp_path / "emavfi_in.mp4"
    _write_mp4(in_mp4, _make_motion_frames(n=6, h=64, w=64), fps=24.0)

    emavfi = build_model("emavfi", context_frames=4).to("cpu")
    flow_py_mp4, mask_py_mp4 = render_flow_video(
        emavfi,
        in_mp4,
        tmp_path / "emavfi_flow_py.mp4",
        out_mask_path=tmp_path / "emavfi_mask_py.mp4",
        device="cpu",
        sync_4x=True,
    )
    flow_meta = probe_video(flow_py_mp4)
    assert flow_meta.nb_frames == 4 * 6 - 3 == 21
    assert flow_meta.pix_fmt == "yuv420p"
    assert mask_py_mp4 is not None and probe_video(mask_py_mp4).nb_frames == 21

    runner = CliRunner()
    slowmo_out = tmp_path / "emavfi_slowmo.mp4"
    flow_cli_out = tmp_path / "emavfi_flow_cli.mp4"
    res = runner.invoke(
        app,
        [
            "slowmo",
            str(in_mp4),
            str(slowmo_out),
            "--arch",
            "emavfi",
            "--context",
            "4",
            "--tile-size",
            "off",
            "--flow-out",
            str(flow_cli_out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert probe_video(slowmo_out).nb_frames == 21
    assert probe_video(flow_cli_out).nb_frames == 21
    assert probe_video(flow_cli_out).pix_fmt == "yuv420p"


def test_t3_6_trainer_val_clip_coverage_under_max_val_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3.6 (F7): Truncated validation (max_val_batches=4, bs=2) covers >=4 distinct val clips."""
    _force_cpu(monkeypatch)
    # 32 frames at K=4, stride=4 gives 20 windows per clip; 8 val clips -> sequential sees only 1 clip.
    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "val_cov_ds",
        num_train=2,
        num_val=8,
        num_test=1,
        num_frames=32,
        height=64,
        width=64,
        seed=99,
    )
    seen_val_clips: set[str] = set()
    orig_getitem = HighFPSSequenceDataset.__getitem__

    def _recording_getitem(self: HighFPSSequenceDataset, idx: int) -> dict[str, Any]:
        sample = orig_getitem(self, idx)
        if self.split == "val":
            seen_val_clips.add(str(sample["clip_id"]))
        return sample

    monkeypatch.setattr(HighFPSSequenceDataset, "__getitem__", _recording_getitem)

    cfg = load_config(
        _REPO_ROOT / "configs" / "smoke.yaml",
        overrides={
            "model.arch": "ifnet",
            "model.context_frames": 4,
            "data.manifest_path": str(manifest),
            "data.patch_size": 64,
            "data.num_workers": 0,
            "loss.perceptual_weight": 0.0,
            "train.epochs": 1,
            "train.batch_size": 2,
            "train.grad_accum_steps": 1,
            "train.max_train_batches": 1,
            "train.max_val_batches": 4,
            "train.output_dir": str(tmp_path / "val_cov_run"),
        },
    )
    Trainer(cfg, device=torch.device("cpu"), eval_lpips=False).run()
    assert len(seen_val_clips) >= 4, f"Expected >=4 distinct val clips, saw {seen_val_clips}"


# =============================================================================
# Tier 4 — Real-World Application Scenarios & Adversarial Invariants
# =============================================================================


def test_t4_0_ifnet_static_detail_and_k4_outer_sensitivity() -> None:
    """T4.0 (F3): IFNet K=4 preserves finite bounded outputs on static bg + moving patch and uses outer frames."""
    torch.manual_seed(101)
    model = build_model("ifnet", context_frames=4).to("cpu")
    model.eval()

    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, 128), torch.linspace(0.0, 1.0, 128), indexing="ij"
    )
    checker = ((torch.floor(xx * 16.0) + torch.floor(yy * 16.0)) % 2.0) * 0.7 + 0.15
    bg = torch.stack([checker, checker * 0.85, 1.0 - checker * 0.5], dim=0)

    def _with_box(cx: int) -> torch.Tensor:
        fr = bg.clone()
        fr[:, 48:80, cx - 12 : cx + 12] = 0.95
        return fr

    anchors_a = torch.stack([_with_box(32), _with_box(48), _with_box(64), _with_box(80)], dim=0)
    anchors_b = torch.stack([_with_box(16), _with_box(48), _with_box(64), _with_box(96)], dim=0)

    with torch.no_grad():
        out_a = model.predict_interval(anchors_a.unsqueeze(0))
        out_b = model.predict_interval(anchors_b.unsqueeze(0))

    assert out_a.frames.shape == (1, 3, 3, 128, 128)
    assert torch.isfinite(out_a.frames).all()
    assert out_a.masks is not None
    assert 0.0 <= float(out_a.masks.min()) <= float(out_a.masks.max()) <= 1.0
    assert float((out_a.frames - out_b.frames).abs().max().item()) > 0.0


def test_t4_1_test_video_ffprobe_and_4n_minus_3_invariants() -> None:
    """T4.1 (F12): Validate test_video.mp4 stream metadata & 4*404 - 3 == 1613 slow-mo invariants."""
    if not _TEST_VIDEO_PATH.is_file():
        if _STRICT_E2E:
            pytest.fail(f"Required target video missing: {_TEST_VIDEO_PATH}")
        pytest.skip(f"Target video not present: {_TEST_VIDEO_PATH}")

    meta = probe_video(_TEST_VIDEO_PATH)
    assert meta.width == 1080
    assert meta.height == 1920
    assert meta.codec_name == "h264"
    assert meta.pix_fmt == "yuv420p"
    assert meta.r_frame_rate == "30000/1001"
    assert meta.nb_frames == 404
    assert meta.has_audio is True
    assert estimate_total_frames(meta) == 404
    assert estimate_total_intervals(meta) == 403
    assert 4 * meta.nb_frames - 3 == 1613

    raw = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(_TEST_VIDEO_PATH),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(raw.stdout)["streams"][0]
    assert int(stream["width"]) == 1080 and int(stream["height"]) == 1920
    assert stream["r_frame_rate"] == "30000/1001"
    assert int(stream["nb_frames"]) == 404


def test_t4_2_adobe240_split_integrity_and_multistride_384_loading() -> None:
    """T4.2 (F5, F6): Verify adobe240 93/20/20 disjoint clips & [4,8,12,16] 384x384 dataset loading."""
    if not _ADOBE240_MANIFEST.is_file():
        if _STRICT_E2E:
            pytest.fail(f"Required dataset manifest missing: {_ADOBE240_MANIFEST}")
        pytest.skip(f"adobe240 manifest not present: {_ADOBE240_MANIFEST}")

    payload = json.loads(_ADOBE240_MANIFEST.read_text(encoding="utf-8"))
    splits = payload["splits"]
    assert (len(splits["train"]), len(splits["val"]), len(splits["test"])) == (93, 20, 20)

    root_dir = (_ADOBE240_MANIFEST.parent / payload["root_dir"]).resolve()
    seen_ids: set[str] = set()
    seen_dirs: set[Path] = set()
    min_hw = 10**9
    min_frames = 10**9

    for split_name in ("train", "val", "test"):
        for entry in splits[split_name]:
            cid = str(entry["clip_id"])
            cdir = (root_dir / entry["clip_dir"]).resolve()
            assert cid not in seen_ids, f"Duplicate clip_id across splits: {cid}"
            assert cdir not in seen_dirs, f"Duplicate clip_dir across splits: {cdir}"
            seen_ids.add(cid)
            seen_dirs.add(cdir)
            min_hw = min(min_hw, int(entry["height"]), int(entry["width"]))
            min_frames = min(min_frames, int(entry["num_frames"]))

    assert len(seen_ids) == 133 and len(seen_dirs) == 133
    assert min_hw >= 720
    assert min_frames >= 236

    ds = HighFPSSequenceDataset(
        _ADOBE240_MANIFEST,
        split="train",
        context_frames=4,
        temporal_strides=[4, 8, 12, 16],
        patch_size=384,
        augment=True,
    )
    assert ds.temporal_strides == (4, 8, 12, 16)
    for idx in (0, len(ds) - 1):
        sample = ds[idx]
        assert sample["anchors"].shape == (4, 3, 384, 384)
        assert sample["targets"].shape == (3, 3, 384, 384)
        assert sample["anchors"].dtype == torch.float32
        assert 0.0 <= float(sample["anchors"].min()) <= float(sample["anchors"].max()) <= 1.0


@requires_heavy_gpu
def test_t4_3_1080x1920_untiled_bf16_vram_and_flavr_fallback() -> None:
    """T4.3 (F1-F4, F8): Untiled 1080x1920 bf16 CUDA VRAM check for IFNet/EMAVFI & FLAVR OOM fallback."""
    if not torch.cuda.is_available():
        if _STRICT_E2E:
            pytest.fail("CUDA required for 1080x1920 bf16 VRAM verification")
        pytest.skip("CUDA not available")

    assert resolve_effective_tile_size("auto", 1080, 1920) is None
    anchors = torch.rand(4, 3, 1080, 1920, dtype=torch.float32)

    for arch, max_mb in (("ifnet", 7500.0), ("emavfi", 11500.0), ("flavr", 11500.0)):
        model: BaseFrameGenerator | None = None
        try:
            model = build_model(arch=arch, context_frames=4).to("cuda")
            infer = VideoSlowMoInferencer(
                model,
                device="cuda",
                amp_dtype="bf16",
                tile_size="auto",
                tile_overlap=64,
                scene_threshold=None,
            )
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            out, cut = infer.interpolate_interval(anchors)
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

            assert cut is False
            assert out.shape == (3, 3, 1080, 1920)
            assert torch.isfinite(out).all()
            assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0
            assert peak_mb < max_mb, f"{arch} K=4 1080x1920 bf16 peak {peak_mb:.1f} MB >= {max_mb}"
        finally:
            release_model(model)


@requires_heavy_gpu
@pytest.mark.parametrize(
    "config_rel",
    [
        "configs/experiments/ifnet_k4_multistride.yaml",
        "configs/experiments/emavfi_k4_multistride.yaml",
    ],
)
def test_t4_4_384x384_bs4_bf16_training_smoke_cuda(tmp_path: Path, config_rel: str) -> None:
    """T4.4 (F2-F4, F6, F10): 384x384 bs=4 bf16 training smoke within 12 GB VRAM budget."""
    if not torch.cuda.is_available():
        if _STRICT_E2E:
            pytest.fail("CUDA required for 384x384 bs=4 bf16 training smoke")
        pytest.skip("CUDA not available")

    cfg_path = _REPO_ROOT / config_rel
    assert cfg_path.is_file(), f"Missing config: {cfg_path}"

    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / f"synth_384_{cfg_path.stem}",
        num_train=3,
        num_val=1,
        num_test=1,
        num_frames=52,
        height=384,
        width=384,
        seed=12,
    )
    run_dir = tmp_path / f"smoke_run_{cfg_path.stem}"

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    res = train_from_config(
        cfg_path,
        overrides={
            "data.manifest_path": str(manifest),
            "data.num_workers": 0,
            "train.epochs": 1,
            "train.warmup_epochs": 0,
            "train.max_train_batches": 2,
            "train.max_val_batches": 1,
            "train.output_dir": str(run_dir),
        },
        eval_lpips=True,
    )
    torch.cuda.synchronize()
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    torch.cuda.empty_cache()

    assert res.epochs_completed == 1
    assert math.isfinite(res.history[0]["loss/total"])
    assert peak_mb < 11500.0, f"{config_rel} 384x384 bs=4 peak {peak_mb:.1f} MB >= 11500 MB"


@requires_heavy_gpu
def test_t4_5_test_video_10_frame_untiled_slowmo_e2e_cuda(tmp_path: Path) -> None:
    """T4.5 (F8, F9, F12): 10-frame 1080x1920 slice of test_video.mp4 -> 37-frame untiled slowmo."""
    if not torch.cuda.is_available():
        if _STRICT_E2E:
            pytest.fail("CUDA required for 1080x1920 test_video slice E2E")
        pytest.skip("CUDA not available")
    if not _TEST_VIDEO_PATH.is_file():
        if _STRICT_E2E:
            pytest.fail(f"Missing target video: {_TEST_VIDEO_PATH}")
        pytest.skip("test_video.mp4 not present")

    slice_mp4 = tmp_path / "slice_10f.mp4"
    out_mp4 = tmp_path / "slice_37f_slowmo.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(_TEST_VIDEO_PATH),
            "-frames:v",
            "10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(slice_mp4),
        ],
        check=True,
    )

    ckpt = _find_checkpoint_in_run(_REPO_ROOT / "runs" / "ifnet_k4_multistride")
    runner = CliRunner()
    cmd = ["slowmo", str(slice_mp4), str(out_mp4), "--tile-size", "auto"]
    if ckpt is not None:
        cmd.extend(["--checkpoint", str(ckpt)])
    else:
        cmd.extend(["--arch", "ifnet", "--context", "4"])

    res = runner.invoke(app, cmd)
    assert res.exit_code == 0, res.output

    out_meta = probe_video(out_mp4)
    assert out_meta.nb_frames == 4 * 10 - 3 == 37
    assert out_meta.width == 1080 and out_meta.height == 1920
    assert out_meta.pix_fmt == "yuv420p"
    assert out_meta.fps == pytest.approx(30000.0 / 1001.0, rel=1e-4)
    assert resolve_effective_tile_size("auto", out_meta.height, out_meta.width) is None


@requires_m3_delivery
def test_t4_6_m3_multistride_adobe240_eval_and_test_video_delivery() -> None:
    """T4.6 (F10, F11, F12): M3 trained checkpoints beat baseline at stride 8/12 & deliver 1613-frame MP4."""
    if not _ADOBE240_MANIFEST.is_file():
        pytest.fail(f"Missing adobe240 manifest: {_ADOBE240_MANIFEST}")

    run_dirs = [
        _REPO_ROOT / "runs" / "ifnet_k4_multistride",
        _REPO_ROOT / "runs" / "emavfi_k4_multistride",
    ]
    ckpts = [c for d in run_dirs if (c := _find_checkpoint_in_run(d)) is not None]
    assert len(ckpts) == 2, f"Expected trained M3 checkpoints in {run_dirs}, found {ckpts}"

    beat_s8 = False
    beat_s12 = False
    for ckpt in ckpts:
        metrics_by_stride: dict[int, Any] = {}
        for stride in (4, 8, 12):
            m = evaluate_checkpoint(
                ckpt,
                manifest_path=_ADOBE240_MANIFEST,
                split="test",
                temporal_stride=stride,
            )
            assert math.isfinite(m.psnr) and math.isfinite(m.ssim) and math.isfinite(m.lpips)
            metrics_by_stride[stride] = m
        if metrics_by_stride[8].psnr > 26.61 and metrics_by_stride[12].psnr > 22.98:
            beat_s8 = True
            beat_s12 = True

    assert beat_s8 and beat_s12, (
        "Expected at least one M3 checkpoint to exceed baseline PSNR (>26.61 @ stride=8, >22.98 @ stride=12)"
    )

    results_dir = _REPO_ROOT / "results"
    delivered_mp4s: list[Path] = []
    if results_dir.is_dir():
        for mp4 in sorted(results_dir.rglob("*.mp4")):
            try:
                meta = probe_video(mp4)
            except Exception:
                continue
            if (
                meta.width == 1080
                and meta.height == 1920
                and meta.nb_frames == 1613
                and meta.pix_fmt == "yuv420p"
            ):
                delivered_mp4s.append(mp4)

    assert delivered_mp4s, (
        "Expected a delivered 1080x1920 1613-frame yuv420p MP4 from test_video.mp4 under results/"
    )
