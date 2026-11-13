"""Dataset generators, MP4 frame extraction, and GoPro/Adobe240fps manifest preparation."""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg")
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm")

# Public dataset mirror metadata (official GoPro Large deblurring/240fps archive + Adobe240 notes).
_DATASET_SOURCES: dict[str, dict[str, str]] = {
    "gopro": {
        "gdrive_id": "1H0PIXvJH4c40pk7ou6nAwoxuR4Qh_Sa2",
        "archive_name": "GOPRO_Large.zip",
        "note": "Official GoPro Large 240fps dataset (train/test sequence split).",
    },
    "adobe240": {
        "url": "https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/DeepVideoDeblurring_Dataset.zip",
        "archive_name": "Adobe240fps.zip",
        "note": "DeepVideoDeblurring / Adobe240fps 240fps handheld dataset.",
    },
}


def _natural_frame_paths(clip_dir: Path) -> list[Path]:
    """Return sorted frame paths inside a clip directory."""
    frames = [p for p in clip_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(frames)


def _render_synthetic_clip(
    clip_dir: Path,
    num_frames: int,
    height: int,
    width: int,
    rng: random.Random,
) -> None:
    """Render an anti-aliased multi-object clip with curved acceleration and occlusions."""
    clip_dir.mkdir(parents=True, exist_ok=True)
    y_grad = np.linspace(0.12, 0.35, height, dtype=np.float32)[:, None]
    x_grad = np.linspace(0.10, 0.40, width, dtype=np.float32)[None, :]
    base_bg = np.stack(
        [
            0.25 * x_grad + 0.55 * y_grad,
            0.35 * (1.0 - x_grad) + 0.30 * y_grad,
            0.45 * x_grad + 0.25 * (1.0 - y_grad),
        ],
        axis=-1,
    )
    # Subtle static textured background grid to make warping/blur clearly measurable.
    yy, xx = np.mgrid[0:height, 0:width]
    grid_pattern = 0.06 * (np.sin(xx * 0.14) * np.cos(yy * 0.14))[..., None]
    bg_uint8 = np.clip((base_bg + grid_pattern) * 255.0, 0, 255).astype(np.uint8)

    # Accelerating / curved foreground objects (circle + rotating checkerboard rectangle).
    cx0 = rng.uniform(0.20, 0.35) * width
    cy0 = rng.uniform(0.25, 0.45) * height
    vx0 = rng.uniform(1.0, 2.2)
    vy0 = rng.uniform(-1.5, 1.5)
    ax = rng.uniform(0.03, 0.08) * (1 if rng.random() > 0.5 else -1)
    ay = rng.uniform(0.04, 0.09)
    radius = max(14, min(height, width) // 11)
    circle_color = (rng.randint(170, 255), rng.randint(60, 160), rng.randint(40, 120))

    # Second occluding bar moving across opposite direction.
    bx0 = rng.uniform(0.65, 0.85) * width
    by0 = rng.uniform(0.45, 0.70) * height
    bvx = -rng.uniform(1.4, 2.6)
    bvy = rng.uniform(-0.8, 0.8)
    bar_w, bar_h = max(24, width // 8), max(16, height // 10)
    bar_color = (rng.randint(40, 120), rng.randint(170, 255), rng.randint(120, 230))

    for t_idx in range(num_frames):
        frame = bg_uint8.copy()
        t = float(t_idx)

        # Curved/accelerating motion: x(t) = x0 + v0*t + 0.5*a*t^2 + sinusoidal wobble.
        cx = int(round((cx0 + vx0 * t + 0.5 * ax * t * t) % width))
        cy = int(round((cy0 + vy0 * t + 0.5 * ay * t * t + 8.0 * math.sin(0.2 * t)) % height))
        cv2.circle(frame, (cx, cy), radius, circle_color, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(
            frame,
            (cx - radius // 4, cy - radius // 4),
            max(4, radius // 3),
            (245, 245, 245),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

        # Rotating textured box occluding background/circle.
        bx = int(round((bx0 + bvx * t) % width))
        by = int(round((by0 + bvy * t) % height))
        angle = t * 4.5
        rect = ((float(bx), float(by)), (float(bar_w), float(bar_h)), angle)
        box_pts = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillPoly(frame, [box_pts], bar_color, lineType=cv2.LINE_AA)
        cv2.polylines(frame, [box_pts], True, (25, 25, 25), thickness=2, lineType=cv2.LINE_AA)

        out_path = clip_dir / f"frame_{t_idx:05d}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))


def build_manifest_from_clips(
    clip_splits: dict[str, list[Path]],
    manifest_path: str | Path,
    root_dir: str | Path,
    min_frames: int = 13,
) -> Path:
    """Validate strict clip-level disjointness and write dataset manifest.json."""
    root = Path(root_dir).resolve()
    manifest_out = Path(manifest_path)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    seen_clips: dict[str, str] = {}
    splits_payload: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for split_name in ("train", "val", "test"):
        for clip_dir in sorted(clip_splits.get(split_name, [])):
            resolved_clip = clip_dir.resolve()
            clip_id = str(resolved_clip.relative_to(root))
            if clip_id in seen_clips:
                raise ValueError(
                    f"Data leakage detected: clip {clip_id!r} present in both "
                    f"{seen_clips[clip_id]!r} and {split_name!r}"
                )
            seen_clips[clip_id] = split_name

            frames = _natural_frame_paths(resolved_clip)
            if len(frames) < min_frames:
                continue

            sample_img = cv2.imread(str(frames[0]))
            if sample_img is None:
                raise ValueError(f"Failed reading sample frame {frames[0]}")
            h, w = sample_img.shape[:2]
            splits_payload[split_name].append(
                {
                    "clip_id": clip_id,
                    "clip_dir": clip_id,
                    "num_frames": len(frames),
                    "height": int(h),
                    "width": int(w),
                    "frames": [p.name for p in frames],
                }
            )

    payload = {
        "version": 1,
        "root_dir": str(root),
        "splits": splits_payload,
    }
    manifest_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_out


def generate_synthetic_dataset(
    out_dir: str | Path = "data/synthetic_smoke",
    num_train: int = 12,
    num_val: int = 4,
    num_test: int = 4,
    num_frames: int = 49,
    height: int = 256,
    width: int = 256,
    seed: int = 42,
) -> Path:
    """Generate an offline synthetic 240fps-like multi-object dataset and manifest.json."""
    if num_frames < 13:
        raise ValueError(f"num_frames must be >= 13 for K=4, stride=4 windows; got {num_frames}")

    root = Path(out_dir).resolve()
    clips_root = root / "clips"
    rng = random.Random(seed)

    clip_splits: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for split_name, count in (("train", num_train), ("val", num_val), ("test", num_test)):
        for idx in range(count):
            clip_dir = clips_root / f"{split_name}_{idx:03d}"
            _render_synthetic_clip(
                clip_dir=clip_dir,
                num_frames=num_frames,
                height=height,
                width=width,
                rng=rng,
            )
            clip_splits[split_name].append(clip_dir)

    return build_manifest_from_clips(clip_splits, root / "manifest.json", root_dir=root)


def _assign_clip_splits(
    clip_dirs: list[Path],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[Path]]:
    """Deterministically partition unique clip directories into train/val/test."""
    if not clip_dirs:
        raise ValueError("No valid video clips found to partition")

    shuffled = list(clip_dirs)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    if n == 1:
        return {"train": shuffled, "val": [], "test": []}
    if n == 2:
        return {"train": [shuffled[0]], "val": [shuffled[1]], "test": []}

    n_test = max(1, round(n * test_ratio))
    n_val = max(1, round(n * val_ratio))
    while n_test + n_val >= n:
        if n_test >= n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break

    test_clips = shuffled[:n_test]
    val_clips = shuffled[n_test : n_test + n_val]
    train_clips = shuffled[n_test + n_val :]
    return {"train": train_clips, "val": val_clips, "test": test_clips}


def prepare_from_mp4(
    source: str | Path,
    out_dir: str | Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    min_frames: int = 13,
) -> Path:
    """Extract frames from custom high-FPS MP4/video files via ffmpeg into clip-split manifest."""
    src_path = Path(source).resolve()
    if src_path.is_file():
        video_files = [src_path]
    elif src_path.is_dir():
        video_files = sorted(
            p for p in src_path.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )
    else:
        raise FileNotFoundError(f"Video source not found: {source}")

    if not video_files:
        raise ValueError(f"No video files ({VIDEO_EXTS}) found under {source}")

    root = Path(out_dir).resolve()
    clips_root = root / "clips"
    clips_root.mkdir(parents=True, exist_ok=True)

    extracted_dirs: list[Path] = []
    for idx, vid_path in enumerate(video_files):
        clip_name = f"{idx:03d}_{vid_path.stem}"
        clip_dir = clips_root / clip_name
        clip_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(vid_path),
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            str(clip_dir / "frame_%05d.png"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed extracting {vid_path}: {proc.stderr.strip()}")
        if len(_natural_frame_paths(clip_dir)) >= min_frames:
            extracted_dirs.append(clip_dir)

    splits = _assign_clip_splits(extracted_dirs, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    return build_manifest_from_clips(splits, root / "manifest.json", root_dir=root, min_frames=min_frames)


def _extract_archive(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    elif suffix in {".tar", ".gz", ".tgz", ".bz2", ".xz"}:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(target_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")


def _discover_gopro_clips(root: Path) -> dict[str, list[Path]]:
    """Organize GoPro Large train/test sequence folders into strict clip-level train/val/test."""
    train_candidates = sorted(
        p for p in root.rglob("*") if p.is_dir() and "train" in p.parts and _natural_frame_paths(p)
    )
    test_candidates = sorted(
        p for p in root.rglob("*") if p.is_dir() and "test" in p.parts and _natural_frame_paths(p)
    )
    # GoPro Large ships both sharp/ and blur/ folders; prefer sharp/ when present.
    train_sharp = [p for p in train_candidates if p.name == "sharp"] or train_candidates
    test_sharp = [p for p in test_candidates if p.name == "sharp"] or test_candidates

    if not train_sharp and not test_sharp:
        raise ValueError(f"No GoPro image sequence folders found under {root}")

    rng = random.Random(42)
    shuffled_train = list(train_sharp)
    rng.shuffle(shuffled_train)
    n_val = max(1, len(shuffled_train) // 5) if len(shuffled_train) > 1 else 0
    return {
        "train": shuffled_train[n_val:],
        "val": shuffled_train[:n_val],
        "test": test_sharp,
    }


def download_and_prepare_dataset(
    name: Literal["gopro", "adobe240"],
    out_dir: str | Path,
    archive_path: str | Path | None = None,
    seed: int = 42,
) -> Path:
    """Download/extract GoPro or Adobe240fps and build a clip-disjoint manifest.json."""
    if name not in _DATASET_SOURCES:
        raise ValueError(f"Unsupported dataset: {name!r}; expected 'gopro' or 'adobe240'")

    root = Path(out_dir).resolve()
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta = _DATASET_SOURCES[name]

    if archive_path is not None:
        src = Path(archive_path).resolve()
        if src.is_dir():
            raw_dir = src
        elif src.is_file():
            _extract_archive(src, raw_dir)
        else:
            raise FileNotFoundError(f"Provided archive_path does not exist: {archive_path}")
    else:
        archive_file = root / meta["archive_name"]
        if not archive_file.exists():
            if name == "gopro":
                import gdown

                gdown.download(id=meta["gdrive_id"], output=str(archive_file), quiet=False)
            else:
                dl_bin = shutil.which("aria2c") or shutil.which("curl") or shutil.which("wget")
                if dl_bin is None:
                    raise RuntimeError("No downloader (aria2c/curl/wget) found in PATH")
                if Path(dl_bin).name == "aria2c":
                    cmd = [dl_bin, "-x", "8", "-s", "8", "-d", str(root), "-o", archive_file.name, meta["url"]]
                elif Path(dl_bin).name == "curl":
                    cmd = [dl_bin, "-L", "-o", str(archive_file), meta["url"]]
                else:
                    cmd = [dl_bin, "-O", str(archive_file), meta["url"]]
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Failed downloading {name} from {meta['url']}. "
                        "Pass --archive-path to use a manually downloaded archive."
                    )
        _extract_archive(archive_file, raw_dir)

    if name == "gopro":
        splits = _discover_gopro_clips(raw_dir)
        manifest_root = raw_dir if archive_path is not None and Path(archive_path).is_dir() else root
        return build_manifest_from_clips(splits, root / "manifest.json", root_dir=manifest_root)

    # Adobe240fps: either extracted video clips or image frame directories.
    vid_files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if vid_files:
        return prepare_from_mp4(raw_dir, out_dir=root, seed=seed)

    frame_dirs = sorted(
        {p.parent for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    )
    if not frame_dirs:
        raise ValueError(f"No clips or videos discovered under {raw_dir}")
    splits = _assign_clip_splits(frame_dirs, val_ratio=0.15, test_ratio=0.15, seed=seed)
    manifest_root = raw_dir if raw_dir not in root.parents else root
    return build_manifest_from_clips(splits, root / "manifest.json", root_dir=manifest_root)
