"""Dataset generators, MP4 frame extraction, and GoPro/Adobe240fps manifest preparation."""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import stat
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg")
VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")

_DATASET_SOURCES: dict[str, dict[str, str]] = {
    "gopro": {
        "gdrive_id": "1H0PIXvJH4c40pk7ou6nAwoxuR4Qh_Sa2",
        "archive_name": "GOPRO_Large.zip",
        "note": "Official GoPro Large 240fps dataset (train/test sequence split).",
    },
    "adobe240": {
        "url": "https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/DeepVideoDeblurring_Dataset_Original_High_FPS_Videos.zip",
        "archive_name": "DeepVideoDeblurring_Dataset_Original_High_FPS_Videos.zip",
        "note": "DeepVideoDeblurring / Adobe240fps original high-FPS handheld video dataset.",
    },
}


def _natural_sort_key(path: Path) -> tuple[Any, ...]:
    """Return a sort key comparing embedded integers numerically (e.g. frame_9 < frame_10)."""
    parts = re.split(r"(\d+)", path.stem)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts) + (path.suffix.lower(),)


def _is_valid_media_file(path: Path, resolved_root: Path, extensions: tuple[str, ...]) -> bool:
    """Return True if `path` is a non-hidden, non-AppleDouble file matching `extensions`."""
    if not path.is_file() or path.suffix.lower() not in extensions:
        return False
    rel_parts = path.relative_to(resolved_root).parts
    return "__MACOSX" not in rel_parts and not any(
        part.startswith("._") or part.startswith(".") for part in rel_parts
    )


def _natural_frame_paths(clip_dir: Path) -> list[Path]:
    """Return naturally sorted frame paths inside a clip directory, skipping hidden/AppleDouble files."""
    frames = [p for p in clip_dir.iterdir() if _is_valid_media_file(p, clip_dir, IMAGE_EXTS)]
    return sorted(frames, key=_natural_sort_key)


def _clear_existing_frames(clip_dir: Path) -> None:
    """Remove stale image frames before regenerating/re-extracting a clip."""
    if not clip_dir.is_dir():
        return
    for p in clip_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            p.unlink()


def _render_synthetic_clip(
    clip_dir: Path,
    num_frames: int,
    height: int,
    width: int,
    rng: random.Random,
) -> None:
    """Render an anti-aliased multi-object clip with curved acceleration and occlusions."""
    clip_dir.mkdir(parents=True, exist_ok=True)
    _clear_existing_frames(clip_dir)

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
    yy, xx = np.mgrid[0:height, 0:width]
    grid_pattern = 0.06 * (np.sin(xx * 0.14) * np.cos(yy * 0.14))[..., None]
    bg_uint8 = np.clip((base_bg + grid_pattern) * 255.0, 0, 255).astype(np.uint8)

    cx0 = rng.uniform(0.20, 0.35) * width
    cy0 = rng.uniform(0.25, 0.45) * height
    vx0 = rng.uniform(1.0, 2.2)
    vy0 = rng.uniform(-1.5, 1.5)
    ax = rng.uniform(0.03, 0.08) * (1 if rng.random() > 0.5 else -1)
    ay = rng.uniform(0.04, 0.09)
    radius = max(14, min(height, width) // 11)
    circle_color = (rng.randint(170, 255), rng.randint(60, 160), rng.randint(40, 120))

    bx0 = rng.uniform(0.65, 0.85) * width
    by0 = rng.uniform(0.45, 0.70) * height
    bvx = -rng.uniform(1.4, 2.6)
    bvy = rng.uniform(-0.8, 0.8)
    bar_w, bar_h = max(24, width // 8), max(16, height // 10)
    bar_color = (rng.randint(40, 120), rng.randint(170, 255), rng.randint(120, 230))

    for t_idx in range(num_frames):
        frame = bg_uint8.copy()
        t = float(t_idx)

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
    allowed_splits = ("train", "val", "test")
    unknown_splits = sorted(set(clip_splits.keys()) - set(allowed_splits))
    if unknown_splits:
        raise ValueError(f"Unknown split key(s) in clip_splits: {unknown_splits}")

    root = Path(root_dir).resolve()
    manifest_out = Path(manifest_path).resolve()
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    seen_clips: dict[str, str] = {}
    splits_payload: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for split_name in allowed_splits:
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

    rel_root = os.path.relpath(root, manifest_out.parent)
    payload = {
        "version": 1,
        "root_dir": rel_root,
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
    if num_train < 0 or num_val < 0 or num_test < 0 or (num_train + num_val + num_test) == 0:
        raise ValueError("num_train/num_val/num_test must be >= 0 with positive total count")
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")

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
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(
            f"Split ratios must satisfy val_ratio >= 0, test_ratio >= 0, and val+test < 1.0; "
            f"got ({val_ratio}, {test_ratio})"
        )

    shuffled = list(clip_dirs)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    if n == 1:
        return {"train": shuffled, "val": [], "test": []}

    n_test = max(1, round(n * test_ratio)) if test_ratio > 0.0 else 0
    n_val = max(1, round(n * val_ratio)) if val_ratio > 0.0 else 0
    while n_test + n_val >= n:
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break

    test_clips = shuffled[:n_test]
    val_clips = shuffled[n_test : n_test + n_val]
    train_clips = shuffled[n_test + n_val :]
    return {"train": train_clips, "val": val_clips, "test": test_clips}


def _discover_video_files(root: Path) -> list[Path]:
    """Find non-hidden, non-AppleDouble video files recursively under `root`."""
    resolved_root = root.resolve()
    return sorted(
        p for p in resolved_root.rglob("*") if _is_valid_media_file(p, resolved_root, VIDEO_EXTS)
    )


def prepare_from_mp4(
    source: str | Path,
    out_dir: str | Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    min_frames: int = 13,
    frame_format: Literal["jpg", "png"] = "jpg",
    jpeg_quality: int = 2,
    max_frames_per_clip: int | None = None,
) -> Path:
    """Extract frames from custom high-FPS MP4/video files via ffmpeg into clip-split manifest."""
    fmt = frame_format.strip().lower()
    if fmt not in {"jpg", "png"}:
        raise ValueError(f"Unsupported frame_format {frame_format!r}; expected 'jpg' or 'png'")
    if not (1 <= jpeg_quality <= 31):
        raise ValueError(f"jpeg_quality must be between 1 and 31, got {jpeg_quality}")
    if max_frames_per_clip is not None and max_frames_per_clip < min_frames:
        raise ValueError(
            f"max_frames_per_clip ({max_frames_per_clip}) must be >= min_frames ({min_frames})"
        )

    src_path = Path(source).resolve()
    if src_path.is_file():
        video_files = [src_path]
    elif src_path.is_dir():
        video_files = _discover_video_files(src_path)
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
        _clear_existing_frames(clip_dir)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(vid_path),
            # Assign strictly monotonic 1:1 timestamps so VFR/burst MP4s don't collide in image2/mjpeg.
            "-vf",
            "setpts=N/240/TB",
            "-r",
            "240",
        ]
        if max_frames_per_clip is not None:
            cmd.extend(["-frames:v", str(max_frames_per_clip)])
        if fmt == "jpg":
            cmd.extend(["-q:v", str(jpeg_quality)])
        else:
            cmd.extend(["-pix_fmt", "rgb24"])
        cmd.append(str(clip_dir / f"frame_%05d.{fmt}"))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed extracting {vid_path}: {proc.stderr.strip()}")
        if len(_natural_frame_paths(clip_dir)) >= min_frames:
            extracted_dirs.append(clip_dir)

    splits = _assign_clip_splits(
        extracted_dirs, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )
    return build_manifest_from_clips(
        splits, root / "manifest.json", root_dir=root, min_frames=min_frames
    )


def _extract_archive(archive_path: Path, target_dir: Path) -> None:
    """Safely extract zip or tar archives, rejecting path traversal and symlinks."""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    suffix = archive_path.suffix.lower()

    if suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                mode = (info.external_attr >> 16) & 0o170000
                if stat.S_ISLNK(mode):
                    raise ValueError(f"Refusing symlink in zip archive: {info.filename!r}")
                dest = (resolved_target / info.filename).resolve()
                if not dest.is_relative_to(resolved_target):
                    raise ValueError(f"Unsafe zip member path (Zip Slip): {info.filename!r}")
            zf.extractall(resolved_target)
    elif suffix in {".tar", ".gz", ".tgz", ".bz2", ".xz"}:
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    raise ValueError(f"Refusing link member in tar archive: {member.name!r}")
                dest = (resolved_target / member.name).resolve()
                if not dest.is_relative_to(resolved_target):
                    raise ValueError(f"Unsafe tar member path (Tar Slip): {member.name!r}")
            tf.extractall(resolved_target, filter="data")
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")


def _discover_image_dirs(root: Path, min_frames: int) -> list[Path]:
    """Find non-hidden sequence directories under `root` containing at least `min_frames` images."""
    resolved_root = root.resolve()
    frame_dirs = sorted(
        {
            p.parent
            for p in resolved_root.rglob("*")
            if _is_valid_media_file(p, resolved_root, IMAGE_EXTS)
        }
    )
    return [fdir for fdir in frame_dirs if len(_natural_frame_paths(fdir)) >= min_frames]


def _discover_gopro_clips(
    root: Path, min_frames: int = 13, seed: int = 42
) -> dict[str, list[Path]]:
    """Organize GoPro Large train/test sequence folders into strict clip-level train/val/test."""
    resolved_root = root.resolve()
    frame_dirs = _discover_image_dirs(resolved_root, min_frames=min_frames)

    train_by_seq: dict[Path, list[Path]] = {}
    test_by_seq: dict[Path, list[Path]] = {}
    for fdir in frame_dirs:
        rel_parts = fdir.relative_to(resolved_root).parts
        seq_key = fdir.parent if fdir.name in {"sharp", "blur", "blur_gamma"} else fdir
        if "train" in rel_parts and "test" not in rel_parts:
            train_by_seq.setdefault(seq_key, []).append(fdir)
        elif "test" in rel_parts and "train" not in rel_parts:
            test_by_seq.setdefault(seq_key, []).append(fdir)

    def _pick_sharp(seq_map: dict[Path, list[Path]]) -> list[Path]:
        chosen: list[Path] = []
        for _seq, dirs in sorted(seq_map.items()):
            sharp_dirs = [d for d in dirs if d.name == "sharp"]
            chosen.append(sharp_dirs[0] if sharp_dirs else sorted(dirs)[0])
        return chosen

    train_clips = _pick_sharp(train_by_seq)
    test_clips = _pick_sharp(test_by_seq)
    if not train_clips and not test_clips:
        raise ValueError(f"No valid GoPro image sequence folders found under {root}")

    shuffled_train = list(train_clips)
    random.Random(seed).shuffle(shuffled_train)
    n_val = max(1, len(shuffled_train) // 5) if len(shuffled_train) > 1 else 0
    return {
        "train": shuffled_train[n_val:],
        "val": shuffled_train[:n_val],
        "test": test_clips,
    }


def _discover_adobe240_clips(raw_dir: Path, min_frames: int = 13) -> list[Path]:
    """Discover unique ground-truth frame sequence directories without splitting paired GT/input."""
    frame_dirs = _discover_image_dirs(raw_dir, min_frames=min_frames)

    by_seq: dict[Path, list[Path]] = {}
    for fdir in frame_dirs:
        if fdir.name.lower() in {"gt", "sharp", "input", "blur", "blur_gamma", "ae_stabilize"}:
            seq_key = fdir.parent
        else:
            seq_key = fdir
        by_seq.setdefault(seq_key, []).append(fdir)

    selected: list[Path] = []
    has_gt = any(d.name.lower() in {"gt", "sharp"} for d in frame_dirs)
    for _seq, dirs in sorted(by_seq.items()):
        preferred = [d for d in dirs if d.name.lower() in {"gt", "sharp"}]
        if preferred:
            selected.append(preferred[0])
        elif not has_gt:
            selected.append(sorted(dirs)[0])
    return selected


def _download_dataset_archive(
    name: Literal["gopro", "adobe240"],
    meta: dict[str, str],
    archive_file: Path,
) -> None:
    """Download a benchmark dataset archive atomically via a temporary staging file."""
    tmp_archive = archive_file.with_name(f".{archive_file.name}.part")
    tmp_archive.unlink(missing_ok=True)
    try:
        if name == "gopro":
            import gdown

            downloaded = gdown.download(id=meta["gdrive_id"], output=str(tmp_archive), quiet=False)
            if downloaded is None:
                raise RuntimeError(
                    f"Failed downloading {name} from Google Drive (id={meta['gdrive_id']}). "
                    "Pass --archive-path to use a manually downloaded archive."
                )
        else:
            dl_bin = shutil.which("aria2c") or shutil.which("curl") or shutil.which("wget")
            if dl_bin is None:
                raise RuntimeError("No downloader (aria2c/curl/wget) found in PATH")
            dl_name = Path(dl_bin).name
            if dl_name == "aria2c":
                cmd = [
                    dl_bin,
                    "-x",
                    "8",
                    "-s",
                    "8",
                    "--allow-overwrite=true",
                    "-d",
                    str(tmp_archive.parent),
                    "-o",
                    tmp_archive.name,
                    meta["url"],
                ]
            elif dl_name == "curl":
                cmd = [dl_bin, "-fL", "-o", str(tmp_archive), meta["url"]]
            else:
                cmd = [dl_bin, "-O", str(tmp_archive), meta["url"]]
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed downloading {name} from {meta['url']}. "
                    "Pass --archive-path to use a manually downloaded archive."
                )

        if not tmp_archive.exists() or tmp_archive.stat().st_size == 0:
            raise RuntimeError(
                f"Downloaded archive for {name} is missing or empty: {tmp_archive}. "
                "Pass --archive-path to use a manually downloaded archive."
            )
        if archive_file.suffix.lower() == ".zip" and not zipfile.is_zipfile(tmp_archive):
            raise RuntimeError(
                f"Downloaded file for {name} is not a valid zip archive. "
                "Pass --archive-path to use a manually downloaded archive."
            )
        tmp_archive.replace(archive_file)
    finally:
        tmp_archive.unlink(missing_ok=True)


def download_and_prepare_dataset(
    name: Literal["gopro", "adobe240"],
    out_dir: str | Path,
    archive_path: str | Path | None = None,
    seed: int = 42,
    min_frames: int = 13,
    frame_format: Literal["jpg", "png"] = "jpg",
    jpeg_quality: int = 2,
    max_frames_per_clip: int | None = None,
) -> Path:
    """Download/extract GoPro or Adobe240fps and build a clip-disjoint manifest.json."""
    if name not in _DATASET_SOURCES:
        raise ValueError(f"Unsupported dataset: {name!r}; expected 'gopro' or 'adobe240'")

    root = Path(out_dir).resolve()
    raw_dir = root / "raw"
    using_external_dir = False
    meta = _DATASET_SOURCES[name]

    if archive_path is not None:
        src = Path(archive_path).resolve()
        if src.is_dir():
            raw_dir = src
            using_external_dir = True
        elif src.is_file():
            _extract_archive(src, raw_dir)
        else:
            raise FileNotFoundError(f"Provided archive_path does not exist: {archive_path}")
    else:
        raw_dir.mkdir(parents=True, exist_ok=True)
        archive_file = root / meta["archive_name"]
        if not archive_file.exists():
            _download_dataset_archive(name, meta, archive_file)
        _extract_archive(archive_file, raw_dir)

    manifest_root = raw_dir if using_external_dir else root

    if name == "gopro":
        splits = _discover_gopro_clips(raw_dir, min_frames=min_frames, seed=seed)
        return build_manifest_from_clips(
            splits, root / "manifest.json", root_dir=manifest_root, min_frames=min_frames
        )

    vid_files = _discover_video_files(raw_dir)
    if vid_files:
        return prepare_from_mp4(
            raw_dir,
            out_dir=root,
            seed=seed,
            min_frames=min_frames,
            frame_format=frame_format,
            jpeg_quality=jpeg_quality,
            max_frames_per_clip=max_frames_per_clip,
        )

    adobe_clips = _discover_adobe240_clips(raw_dir, min_frames=min_frames)
    if not adobe_clips:
        raise ValueError(f"No clips or videos with >= {min_frames} frames found under {raw_dir}")
    splits = _assign_clip_splits(adobe_clips, val_ratio=0.15, test_ratio=0.15, seed=seed)
    return build_manifest_from_clips(
        splits, root / "manifest.json", root_dir=manifest_root, min_frames=min_frames
    )
