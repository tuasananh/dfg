"""Stage 1 tests for dataset preparation, sliding-window indexing, leakage guards, and composite losses."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import lpips
import pytest
import torch
import torch.nn as nn

from dfg.config import LossConfig
from dfg.data.dataset import HighFPSSequenceDataset
from dfg.data.prepare import (
    build_manifest_from_clips,
    generate_synthetic_dataset,
    prepare_from_mp4,
)
from dfg.losses.composite import (
    CharbonnierLoss,
    CompositeLoss,
    LaplacianPyramidLoss,
)


def test_synthetic_dataset_and_clip_disjointness(tmp_path: Path) -> None:
    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "synth",
        num_train=4,
        num_val=2,
        num_test=2,
        num_frames=21,
        height=128,
        width=128,
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    train_ids = {e["clip_id"] for e in payload["splits"]["train"]}
    val_ids = {e["clip_id"] for e in payload["splits"]["val"]}
    test_ids = {e["clip_id"] for e in payload["splits"]["test"]}
    assert len(train_ids) == 4
    assert len(val_ids) == 2
    assert len(test_ids) == 2
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    ds_k2 = HighFPSSequenceDataset(
        manifest, split="val", context_frames=2, patch_size=128, augment=False
    )
    ds_k4 = HighFPSSequenceDataset(
        manifest, split="val", context_frames=4, patch_size=128, augment=False
    )
    assert len(ds_k2) == len(ds_k4) > 0

    item2 = ds_k2[0]
    item4 = ds_k4[0]
    assert item2["anchors"].shape == (2, 3, 128, 128)
    assert item4["anchors"].shape == (4, 3, 128, 128)
    assert item4["targets"].shape == (3, 3, 128, 128)
    # K=2 anchors match the central [I_0, I_1] of K=4 anchors.
    assert torch.allclose(item2["anchors"][0], item4["anchors"][1])
    assert torch.allclose(item2["anchors"][1], item4["anchors"][2])
    assert 0.0 <= item4["anchors"].min() <= item4["anchors"].max() <= 1.0


def test_leakage_rejection_and_temporal_reversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "synth",
        num_train=2,
        num_val=1,
        num_test=1,
        num_frames=17,
        height=64,
        width=64,
    )

    # Inject duplicate clip across splits and verify rejection.
    leaked_payload = json.loads(manifest.read_text(encoding="utf-8"))
    leaked_payload["splits"]["val"].append(leaked_payload["splits"]["train"][0])
    leaked_manifest = tmp_path / "leaked.json"
    leaked_manifest.write_text(json.dumps(leaked_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Data leakage"):
        HighFPSSequenceDataset(leaked_manifest, split="train", patch_size=64)

    with pytest.raises(ValueError, match="Data leakage"):
        build_manifest_from_clips(
            {
                "train": [tmp_path / "synth/clips/train_000"],
                "val": [tmp_path / "synth/clips/train_000"],
            },
            tmp_path / "m2.json",
            root_dir=tmp_path / "synth",
        )

    # Verify temporal reversal reverses both anchors and targets synchronously.
    ds_noaug = HighFPSSequenceDataset(
        manifest, split="train", context_frames=4, patch_size=64, augment=False
    )
    ds_aug = HighFPSSequenceDataset(
        manifest, split="train", context_frames=4, patch_size=64, augment=True
    )

    # Force only temporal reversal (skip H/V flips: 0.9, 0.9; trigger temporal reversal: 0.1).
    seq = iter([0.9, 0.9, 0.1])
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.tensor(next(seq)))
    monkeypatch.setattr(torch, "randint", lambda low, high, *a, **k: torch.tensor(0))

    orig = ds_noaug[0]
    rev = ds_aug[0]
    assert torch.allclose(rev["anchors"], torch.flip(orig["anchors"], dims=[0]))
    assert torch.allclose(rev["targets"], torch.flip(orig["targets"], dims=[0]))


def test_prepare_from_mp4_roundtrip(tmp_path: Path) -> None:
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir()
    for i in range(3):
        out_mp4 = vid_dir / f"clip_{i}.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.6:size=128x128:rate=30",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)

    manifest = prepare_from_mp4(vid_dir, out_dir=tmp_path / "mp4_ds", min_frames=13)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(payload["splits"]["train"]) == 1
    assert len(payload["splits"]["val"]) == 1
    assert len(payload["splits"]["test"]) == 1


def test_composite_loss_gradients_and_perceptual_fp32(monkeypatch: pytest.MonkeyPatch) -> None:
    target = torch.rand(2, 3, 3, 64, 64)
    clean_pred = target.clone().requires_grad_(True)
    noisy_pred = (target + 0.2 * torch.randn_like(target)).clamp(0.0, 1.0).requires_grad_(True)

    c_loss = CharbonnierLoss(eps=1e-3)
    l_loss = LaplacianPyramidLoss(levels=4)
    assert c_loss(target, target) < c_loss(noisy_pred, target)
    assert l_loss(target, target) < l_loss(noisy_pred, target)

    comp = CompositeLoss(
        LossConfig(charbonnier_weight=1.0, laplacian_weight=0.5, perceptual_weight=0.0)
    )
    val_clean, stats_clean = comp(clean_pred, target)
    val_noisy, stats_noisy = comp(noisy_pred, target)
    assert val_clean < val_noisy
    assert stats_clean["loss/perceptual"] == 0.0
    assert stats_noisy["loss/total"] > 0.0

    val_noisy.backward()
    assert noisy_pred.grad is not None
    assert torch.isfinite(noisy_pred.grad).all()

    # Verify PerceptualLoss enforces eval mode and float32 inputs without downloading weights.
    class _DummyLPIPS(nn.Module):
        def __init__(self, **kwargs: object) -> None:
            super().__init__()
            self.dummy_param = nn.Parameter(torch.ones(1))
            self.last_dtype: torch.dtype | None = None

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            self.last_dtype = x.dtype
            return (x - y).abs().mean()

    monkeypatch.setattr(lpips, "LPIPS", _DummyLPIPS)
    comp_p = CompositeLoss(LossConfig(perceptual_weight=0.1))
    comp_p.train(True)
    assert comp_p.perceptual is not None
    assert comp_p.perceptual.lpips_fn.training is False
    assert all(not p.requires_grad for p in comp_p.perceptual.lpips_fn.parameters())

    pred_bf16 = torch.rand(1, 3, 3, 64, 64, dtype=torch.bfloat16, requires_grad=True)
    targ_bf16 = torch.rand(1, 3, 3, 64, 64, dtype=torch.bfloat16)
    loss_p, stats_p = comp_p(pred_bf16, targ_bf16)
    loss_p.backward()
    assert comp_p.perceptual.lpips_fn.last_dtype == torch.float32
    assert stats_p["loss/perceptual"] > 0.0
