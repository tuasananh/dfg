"""Stage 1 tests for dataset preparation, sliding-window indexing, leakage guards, and composite losses."""

from __future__ import annotations

import json
import os
import subprocess
import tarfile
import zipfile
from pathlib import Path

import cv2
import lpips
import numpy as np
import pytest
import torch
import torch.nn as nn

from dfg.config import LossConfig
from dfg.data.dataset import HighFPSSequenceDataset
from dfg.data.prepare import (
    _DATASET_SOURCES,
    _extract_archive,
    _natural_frame_paths,
    build_manifest_from_clips,
    download_and_prepare_dataset,
    generate_synthetic_dataset,
    prepare_from_mp4,
)
from dfg.losses.composite import (
    CharbonnierLoss,
    CompositeLoss,
    LaplacianPyramidLoss,
)


def test_natural_frame_sort_and_hidden_skip(tmp_path: Path) -> None:
    clip = tmp_path / "clip"
    clip.mkdir()
    for name in ("frame_10.png", "frame_2.png", "frame_1.png", "._frame_1.png", ".hidden.png"):
        (clip / name).write_bytes(b"0")
    ordered = [p.name for p in _natural_frame_paths(clip)]
    assert ordered == ["frame_1.png", "frame_2.png", "frame_10.png"]


def test_archive_extraction_rejects_traversal(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.txt", "evil")
    with pytest.raises(ValueError, match="Zip Slip"):
        _extract_archive(bad_zip, tmp_path / "out_zip")

    bad_tar = tmp_path / "evil.tar"
    with tarfile.open(bad_tar, "w") as tf:
        info = tarfile.TarInfo(name="../outside.txt")
        data = b"evil"
        info.size = len(data)
        import io

        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="Tar Slip"):
        _extract_archive(bad_tar, tmp_path / "out_tar")


def test_gopro_and_adobe240_discovery_isolation(tmp_path: Path) -> None:
    # Nest GoPro under a directory literally named "test" to ensure ancestor path parts do not collide.
    gopro_src = tmp_path / "test" / "gopro_raw"
    for split, seq in (
        ("train", "GOPR0372_07_00"),
        ("train", "GOPR0374_11_00"),
        ("test", "GOPR0384_11_00"),
    ):
        for sub in ("sharp", "blur"):
            d = gopro_src / split / seq / sub
            d.mkdir(parents=True)
            for i in range(15):
                img = np.full((64, 64, 3), 100 + i, dtype=np.uint8)
                cv2.imwrite(str(d / f"{i + 1}.png"), img)
        # Also include an AppleDouble file that must be ignored.
        (gopro_src / split / seq / "sharp" / "._1.png").write_bytes(b"appledouble")

    m_gopro = download_and_prepare_dataset(
        "gopro", out_dir=tmp_path / "gopro_out", archive_path=gopro_src
    )
    gopro_payload = json.loads(m_gopro.read_text(encoding="utf-8"))
    assert len(gopro_payload["splits"]["train"]) == 1
    assert len(gopro_payload["splits"]["val"]) == 1
    assert len(gopro_payload["splits"]["test"]) == 1
    assert all(
        "sharp" in e["clip_id"]
        for s in ("train", "val", "test")
        for e in gopro_payload["splits"][s]
    )

    # Paired Adobe240 GT/input/ae_stabilize subfolders must never leak, and blurry-only scenes are skipped if GT exists.
    adobe_src = tmp_path / "adobe_raw"
    for seq_idx in range(4):
        for sub in ("GT", "input"):
            d = adobe_src / "quantitative_datasets" / f"seq_{seq_idx}" / sub
            d.mkdir(parents=True)
            for i in range(15):
                img = np.full((64, 64, 3), 50 + seq_idx * 10 + i, dtype=np.uint8)
                cv2.imwrite(str(d / f"frame_{i}.png"), img)
    for sub in ("input", "ae_stabilize"):
        d = adobe_src / "qualitative_datasets" / "blurry_only" / sub
        d.mkdir(parents=True)
        for i in range(15):
            img = np.full((64, 64, 3), 180 + i, dtype=np.uint8)
            cv2.imwrite(str(d / f"frame_{i}.png"), img)
    m_adobe = download_and_prepare_dataset(
        "adobe240", out_dir=adobe_src / "prepared", archive_path=adobe_src
    )
    adobe_payload = json.loads(m_adobe.read_text(encoding="utf-8"))
    total_adobe = sum(len(adobe_payload["splits"][s]) for s in ("train", "val", "test"))
    assert total_adobe == 4
    assert all(
        "GT" in e["clip_id"] for s in ("train", "val", "test") for e in adobe_payload["splits"][s]
    )

    # Without GT folders, qualitative input + ae_stabilize under one scene deduplicate to 1 clip.
    qual_only = tmp_path / "adobe_qual_only"
    for seq_idx in range(3):
        for sub in ("input", "ae_stabilize"):
            d = qual_only / f"scene_{seq_idx}" / sub
            d.mkdir(parents=True)
            for i in range(15):
                img = np.full((64, 64, 3), 40 + i, dtype=np.uint8)
                cv2.imwrite(str(d / f"frame_{i}.png"), img)
    m_qual = download_and_prepare_dataset(
        "adobe240", out_dir=tmp_path / "adobe_qual_out", archive_path=qual_only
    )
    qual_payload = json.loads(m_qual.read_text(encoding="utf-8"))
    assert sum(len(qual_payload["splits"][s]) for s in ("train", "val", "test")) == 3


def test_adobe240_source_and_download_atomicity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    real_run = subprocess.run
    assert (
        "DeepVideoDeblurring_Dataset_Original_High_FPS_Videos.zip"
        in _DATASET_SOURCES["adobe240"]["url"]
    )
    assert (
        _DATASET_SOURCES["adobe240"]["archive_name"]
        == "DeepVideoDeblurring_Dataset_Original_High_FPS_Videos.zip"
    )

    # 1. Google Drive failure returning None cleans up staging files and raises RuntimeError.
    import gdown

    monkeypatch.setattr(gdown, "download", lambda *a, **k: None)
    gopro_out = tmp_path / "gopro_fail"
    with pytest.raises(RuntimeError, match="Failed downloading gopro"):
        download_and_prepare_dataset("gopro", out_dir=gopro_out)
    assert not (gopro_out / _DATASET_SOURCES["gopro"]["archive_name"]).exists()
    assert not list(gopro_out.glob("*.part"))

    # 2. HTTP downloader writing non-zip (e.g., HTML error page) fails validation cleanly.
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/curl" if name == "curl" else None)

    def _fake_curl_html(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text("<html>Not a zip</html>", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_curl_html)
    adobe_fail = tmp_path / "adobe_bad_zip"
    with pytest.raises(RuntimeError, match="not a valid zip archive"):
        download_and_prepare_dataset("adobe240", out_dir=adobe_fail)
    assert not (adobe_fail / _DATASET_SOURCES["adobe240"]["archive_name"]).exists()
    assert not list(adobe_fail.glob("*.part"))

    # 3. Happy path: downloaded Adobe240 high-FPS video zip with __MACOSX junk extracts and prepares cleanly.
    src_m4v = tmp_path / "sample.m4v"
    real_run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.6:size=128x128:rate=30",
            "-f",
            "mp4",
            "-pix_fmt",
            "yuv420p",
            str(src_m4v),
        ],
        check=True,
    )
    valid_zip = tmp_path / "valid_adobe.zip"
    with zipfile.ZipFile(valid_zip, "w") as zf:
        zf.write(src_m4v, arcname="high_fps_videos/clip_00.m4v")
        zf.writestr("__MACOSX/._clip_00.m4v", b"appledouble")

    def _fake_curl_zip(
        cmd: list[str], check: bool = False, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if Path(cmd[0]).name == "curl":
            assert "-fL" in cmd
            out_idx = cmd.index("-o") + 1
            shutil.copy2(valid_zip, cmd[out_idx])
            return subprocess.CompletedProcess(cmd, 0)
        return real_run(cmd, check=check, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(subprocess, "run", _fake_curl_zip)
    adobe_ok = tmp_path / "adobe_ok"
    m_ok = download_and_prepare_dataset("adobe240", out_dir=adobe_ok, min_frames=13)
    ok_payload = json.loads(m_ok.read_text(encoding="utf-8"))
    assert len(ok_payload["splits"]["train"]) == 1
    assert (adobe_ok / _DATASET_SOURCES["adobe240"]["archive_name"]).exists()
    assert not list(adobe_ok.glob("*.part"))


def test_synthetic_dataset_cwd_portability_and_leakage_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir = tmp_path / "synth"
    manifest = generate_synthetic_dataset(
        out_dir=ds_dir,
        num_train=4,
        num_val=2,
        num_test=2,
        num_frames=21,
        height=128,
        width=128,
    )
    # Regenerating with fewer frames cleans stale trailing PNGs.
    manifest = generate_synthetic_dataset(
        out_dir=ds_dir,
        num_train=4,
        num_val=2,
        num_test=2,
        num_frames=17,
        height=128,
        width=128,
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["root_dir"] == "."
    assert payload["splits"]["train"][0]["num_frames"] == 17

    # Load from a completely different working directory to verify relative root_dir portability.
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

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
    assert torch.allclose(item2["anchors"][0], item4["anchors"][1])
    assert torch.allclose(item2["anchors"][1], item4["anchors"][2])
    assert 0.0 <= item4["anchors"].min() <= item4["anchors"].max() <= 1.0

    # Alias clip_dir leakage (different clip_id pointing to same physical directory via symlink).
    alias_link = ds_dir / "clips" / "val_alias"
    os.symlink(ds_dir / "clips" / "train_000", alias_link)
    leaked = json.loads(manifest.read_text(encoding="utf-8"))
    leaked["splits"]["val"].append(
        {
            "clip_id": "alias_id",
            "clip_dir": "clips/val_alias",
            "num_frames": 17,
            "height": 128,
            "width": 128,
            "frames": leaked["splits"]["train"][0]["frames"],
        }
    )
    leaked_path = ds_dir / "leaked_alias.json"
    leaked_path.write_text(json.dumps(leaked), encoding="utf-8")
    with pytest.raises(ValueError, match="Data leakage"):
        HighFPSSequenceDataset(leaked_path, split="train", patch_size=128)

    with pytest.raises(ValueError, match="Data leakage"):
        build_manifest_from_clips(
            {
                "train": [ds_dir / "clips/train_000"],
                "val": [ds_dir / "clips/train_000"],
            },
            tmp_path / "m2.json",
            root_dir=ds_dir,
        )

    # Empty sample error when temporal_stride exceeds clip length.
    with pytest.raises(ValueError, match="No valid 4x samples"):
        HighFPSSequenceDataset(
            manifest, split="train", context_frames=4, temporal_stride=8, patch_size=128
        )

    # Multi-stride dataset pooling (stride=4 and stride=8) on a 25-frame sequence.
    ms_manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "synth_ms",
        num_train=1,
        num_val=1,
        num_test=1,
        num_frames=29,
        height=64,
        width=64,
    )
    ds_s4 = HighFPSSequenceDataset(
        ms_manifest,
        split="train",
        context_frames=4,
        temporal_stride=4,
        patch_size=64,
        augment=False,
    )
    ds_s8 = HighFPSSequenceDataset(
        ms_manifest,
        split="train",
        context_frames=4,
        temporal_stride=8,
        patch_size=64,
        augment=False,
    )
    ds_ms = HighFPSSequenceDataset(
        ms_manifest,
        split="train",
        context_frames=4,
        temporal_strides=[4, 8, 4],
        patch_size=64,
        augment=False,
    )
    assert ds_ms.temporal_strides == (4, 8)
    assert len(ds_ms) == len(ds_s4) + len(ds_s8)
    assert ds_ms[0]["anchors"].shape == (4, 3, 64, 64)
    assert ds_ms[-1]["targets"].shape == (3, 3, 64, 64)

    with pytest.raises(ValueError, match="temporal_strides"):
        HighFPSSequenceDataset(ms_manifest, split="train", temporal_strides=[], patch_size=64)
    with pytest.raises(ValueError, match="positive multiple of 4"):
        HighFPSSequenceDataset(ms_manifest, split="train", temporal_strides=[4, 6], patch_size=64)


def test_temporal_reversal_and_spatial_augmentations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "synth",
        num_train=2,
        num_val=1,
        num_test=1,
        num_frames=17,
        height=96,
        width=96,
    )
    ds_noaug = HighFPSSequenceDataset(
        manifest, split="train", context_frames=4, patch_size=64, augment=False
    )
    ds_aug = HighFPSSequenceDataset(
        manifest, split="train", context_frames=4, patch_size=64, augment=True
    )

    # Force center crop (top=16, left=16), no H/V flips (0.9, 0.9), and temporal reversal (0.1).
    rand_vals = iter([0.9, 0.9, 0.1])
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.tensor(next(rand_vals)))
    monkeypatch.setattr(torch, "randint", lambda low, high, *a, **k: torch.tensor(16))

    orig = ds_noaug[0]
    rev = ds_aug[0]
    assert torch.allclose(rev["anchors"], torch.flip(orig["anchors"], dims=[0]))
    assert torch.allclose(rev["targets"], torch.flip(orig["targets"], dims=[0]))


def test_prepare_from_mp4_roundtrip_and_load(tmp_path: Path) -> None:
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

    # Plant __MACOSX and AppleDouble fake videos that must be ignored during discovery.
    macosx_dir = vid_dir / "__MACOSX"
    macosx_dir.mkdir()
    (macosx_dir / "._clip_0.mp4").write_bytes(b"appledouble")
    (vid_dir / "._clip_1.mp4").write_bytes(b"appledouble")

    manifest = prepare_from_mp4(vid_dir, out_dir=tmp_path / "mp4_ds", min_frames=13)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(payload["splits"]["train"]) == 1
    assert len(payload["splits"]["val"]) == 1
    assert len(payload["splits"]["test"]) == 1
    assert all(
        f.endswith(".jpg")
        for s in ("train", "val", "test")
        for e in payload["splits"][s]
        for f in e["frames"]
    )

    manifest_capped = prepare_from_mp4(
        vid_dir,
        out_dir=tmp_path / "mp4_ds_png",
        min_frames=13,
        frame_format="png",
        max_frames_per_clip=14,
    )
    capped_payload = json.loads(manifest_capped.read_text(encoding="utf-8"))
    for s in ("train", "val", "test"):
        for e in capped_payload["splits"][s]:
            assert e["num_frames"] == 14
            assert all(f.endswith(".png") for f in e["frames"])

    with pytest.raises(ValueError, match="Unsupported frame_format"):
        prepare_from_mp4(vid_dir, out_dir=tmp_path / "mp4_bad_fmt", frame_format="bmp")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_frames_per_clip"):
        prepare_from_mp4(
            vid_dir, out_dir=tmp_path / "mp4_bad_cap", min_frames=13, max_frames_per_clip=10
        )

    ds = HighFPSSequenceDataset(
        manifest, split="train", context_frames=4, patch_size=64, augment=False
    )
    sample = ds[0]
    assert sample["anchors"].shape == (4, 3, 64, 64)
    assert sample["targets"].shape == (3, 3, 64, 64)


def test_composite_loss_autocast_odd_dims_and_perceptual(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    target = torch.rand(2, 3, 3, 64, 64)
    clean_pred = target.clone().requires_grad_(True)
    noisy_pred = (target + 0.2 * torch.randn_like(target)).clamp(0.0, 1.0).requires_grad_(True)

    c_loss = CharbonnierLoss(eps=1e-3)
    l_loss = LaplacianPyramidLoss(levels=4)
    assert c_loss(target, target) < c_loss(noisy_pred, target)
    assert l_loss(target, target).item() == pytest.approx(0.0, abs=1e-6)
    assert l_loss(target, target) < l_loss(noisy_pred, target)

    # Constant image unit DC gain & odd spatial dimension test.
    const_img = torch.full((1, 3, 65, 63), 0.42)
    down = l_loss._downsample(const_img)
    up = l_loss._upsample(down, target_hw=(65, 63))
    assert up.shape == const_img.shape
    assert torch.allclose(up, const_img, atol=1e-5)

    # Small tensor fallback (< 3x3 at deep pyramid level) must not crash.
    small = torch.rand(1, 3, 16, 16)
    assert torch.isfinite(l_loss(small, small * 0.5))

    # Shape mismatch must raise ValueError instead of silently broadcasting.
    with pytest.raises(ValueError, match="Shape mismatch"):
        c_loss(torch.rand(1, 1, 3, 32, 32), torch.rand(1, 3, 3, 32, 32))

    comp = CompositeLoss(
        LossConfig(charbonnier_weight=1.0, laplacian_weight=0.5, perceptual_weight=0.0)
    )
    val_clean, stats_clean = comp(clean_pred, target)
    val_noisy, stats_noisy = comp(noisy_pred, target)
    assert val_clean < val_noisy
    assert stats_clean["loss/perceptual"] == 0.0
    assert stats_noisy["loss/total"] == pytest.approx(
        stats_noisy["loss/charbonnier"] + 0.5 * stats_noisy["loss/laplacian"], rel=1e-5
    )

    val_noisy.backward()
    assert noisy_pred.grad is not None and torch.isfinite(noisy_pred.grad).all()

    # Verify PerceptualLoss & Laplacian run strictly in float32 under active bf16 autocast and clamp [-1, 1].
    class _DummyLPIPS(nn.Module):
        def __init__(self, **kwargs: object) -> None:
            super().__init__()
            self.dummy_param = nn.Parameter(torch.ones(1))
            self.last_dtype: torch.dtype | None = None
            self.last_range: tuple[float, float] | None = None

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            self.last_dtype = x.dtype
            self.last_range = (float(x.min().item()), float(x.max().item()))
            return ((x - y) * self.dummy_param).abs().mean()

    monkeypatch.setattr(lpips, "LPIPS", _DummyLPIPS)
    comp_p = CompositeLoss(LossConfig(perceptual_weight=0.1))
    comp_p.train(True)
    assert comp_p.perceptual is not None
    assert comp_p.perceptual.training is False
    assert comp_p.perceptual.lpips_fn.training is False
    assert all(not p.requires_grad for p in comp_p.perceptual.lpips_fn.parameters())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    comp_p = comp_p.to(device)
    pred_oob = torch.linspace(-0.5, 1.5, steps=1 * 3 * 3 * 64 * 64, device=device).reshape(
        1, 3, 3, 64, 64
    )
    pred_oob = pred_oob.detach().requires_grad_(True)
    targ_oob = torch.rand(1, 3, 3, 64, 64, device=device)

    with torch.amp.autocast(device, dtype=torch.bfloat16):
        loss_p, stats_p = comp_p(pred_oob, targ_oob)
    loss_p.backward()

    assert loss_p.dtype == torch.float32
    assert comp_p.perceptual.lpips_fn.last_dtype == torch.float32
    assert comp_p.perceptual.lpips_fn.last_range == pytest.approx((-1.0, 1.0), abs=1e-5)
    assert comp_p.perceptual.lpips_fn.dummy_param.grad is None
    assert stats_p["loss/perceptual"] > 0.0


def test_vgg_style_loss_and_composite_style_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify optional Gram-matrix style loss in float32 without impacting default style_weight=0."""
    import torchvision.models as tv_models

    class _DummyVGG(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            in_ch = 3
            for i in range(16):
                if i in (0, 2, 5, 7, 10, 12, 14):
                    out_ch = 4 if i < 5 else (8 if i < 10 else 12)
                    layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
                    in_ch = out_ch
                elif i in (4, 9):
                    layers.append(nn.MaxPool2d(2))
                else:
                    layers.append(nn.ReLU(inplace=False))
            self.features = nn.Sequential(*layers)

    monkeypatch.setattr(tv_models, "vgg16", lambda **kwargs: _DummyVGG())

    comp = CompositeLoss(LossConfig(perceptual_weight=0.0, style_weight=0.25))
    comp.train(True)
    assert comp.style is not None
    assert comp.style.training is False
    assert all(not p.requires_grad for p in comp.style.parameters())

    pred = torch.rand(1, 2, 3, 64, 64, requires_grad=True)
    targ = torch.rand(1, 2, 3, 64, 64)
    loss_same, stats_same = comp(targ, targ)
    assert stats_same["loss/style"] == pytest.approx(0.0, abs=1e-6)
    assert float(loss_same.item()) > 0.0  # Charbonnier eps > 0

    loss_diff, stats_diff = comp(pred, targ)
    loss_diff.backward()
    assert stats_diff["loss/style"] > 0.0
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
