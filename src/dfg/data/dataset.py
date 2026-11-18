"""PyTorch sliding-window dataset for 4x slow-mo frame interpolation (K=2 and K=4)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dfg.config import VALID_CONTEXT_FRAMES, is_strict_int


@dataclass(frozen=True)
class WindowSample:
    """Index record pointing to one 4x interpolation gap inside a clip.

    `anchor_idx` is the index of the left endpoint $I_0$ in the clip's frame list.
    """

    clip_id: str
    clip_dir: Path
    anchor_files: tuple[str, ...]
    target_files: tuple[str, str, str]
    anchor_idx: int


def _load_rgb_float(path: Path) -> np.ndarray:
    """Load an image file as RGB float32 numpy array normalized to [0, 1] of shape (H, W, 3)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed loading frame image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def _validate_temporal_stride(stride: int) -> int:
    """Validate that a temporal stride is a positive integer multiple of 4."""
    if not is_strict_int(stride) or stride < 4 or stride % 4 != 0:
        raise ValueError(f"temporal_stride must be a positive multiple of 4, got {stride!r}")
    return stride


class HighFPSSequenceDataset(Dataset[dict[str, Any]]):
    """Loads K ∈ {2, 4} anchor frames and 3 intermediate ground-truth frames per 4x gap."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        context_frames: int = 4,
        temporal_stride: int = 4,
        temporal_strides: Sequence[int] | None = None,
        patch_size: int | None = 256,
        augment: bool = True,
        align_bounds_to_k4: bool = True,
        allow_empty: bool = False,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be 'train', 'val', or 'test'; got {split!r}")
        if not is_strict_int(context_frames) or context_frames not in VALID_CONTEXT_FRAMES:
            raise ValueError(f"context_frames must be 2 or 4, got {context_frames!r}")
        validated_default = _validate_temporal_stride(temporal_stride)
        if temporal_strides is not None:
            if isinstance(temporal_strides, (str, bytes)) or not len(temporal_strides):
                raise ValueError(
                    f"temporal_strides must be a non-empty sequence of multiples of 4, got {temporal_strides!r}"
                )
            resolved_strides = tuple(
                dict.fromkeys(_validate_temporal_stride(s) for s in temporal_strides)
            )
        else:
            resolved_strides = (validated_default,)
        if patch_size is not None and (not is_strict_int(patch_size) or patch_size <= 0):
            raise ValueError(f"patch_size must be a positive int or None, got {patch_size!r}")

        self.manifest_path = Path(manifest_path).resolve()
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "root_dir" not in payload or "splits" not in payload:
            raise ValueError(f"Invalid manifest schema in {self.manifest_path}")
        raw_root = Path(payload["root_dir"])
        self.root_dir = (
            raw_root if raw_root.is_absolute() else (self.manifest_path.parent / raw_root)
        ).resolve()
        splits_map = payload["splits"]
        if not isinstance(splits_map, dict):
            raise ValueError(f"Invalid manifest 'splits' mapping in {self.manifest_path}")

        resolved_entries = self._validate_and_resolve_splits(splits_map)

        self.split = split
        self.context_frames = context_frames
        self.temporal_stride = validated_default
        self.temporal_strides = resolved_strides
        self.patch_size = patch_size
        self.augment = augment and (split == "train")

        self.samples = self._build_window_samples(resolved_entries, align_bounds_to_k4)
        if not self.samples and not allow_empty:
            raise ValueError(
                f"No valid 4x samples found for split={split!r} "
                f"(context_frames={context_frames}, temporal_strides={resolved_strides}) "
                f"in {self.manifest_path}"
            )

    def _validate_and_resolve_splits(
        self, splits_map: dict[str, Any]
    ) -> dict[str, list[tuple[dict[str, Any], Path]]]:
        """Validate strict clip_id & resolved clip_dir disjointness and guard against path traversal."""
        seen_ids: dict[str, str] = {}
        seen_dirs: dict[Path, str] = {}
        resolved_by_split: dict[str, list[tuple[dict[str, Any], Path]]] = {}

        for s_name in ("train", "val", "test"):
            resolved_by_split[s_name] = []
            for entry in splits_map.get(s_name, []):
                cid = entry["clip_id"]
                raw_clip = Path(entry["clip_dir"])
                if raw_clip.is_absolute():
                    raise ValueError(f"clip_dir in manifest must be relative, got {raw_clip!r}")
                resolved_clip = (self.root_dir / raw_clip).resolve()
                if not resolved_clip.is_relative_to(self.root_dir):
                    raise ValueError(
                        f"clip_dir escapes root_dir {self.root_dir}: {entry['clip_dir']!r}"
                    )

                if cid in seen_ids:
                    raise ValueError(
                        f"Data leakage in manifest {self.manifest_path}: "
                        f"clip_id {cid!r} appears in both {seen_ids[cid]!r} and {s_name!r}"
                    )
                if resolved_clip in seen_dirs:
                    raise ValueError(
                        f"Data leakage in manifest {self.manifest_path}: "
                        f"clip_dir {resolved_clip} appears in both "
                        f"{seen_dirs[resolved_clip]!r} and {s_name!r}"
                    )
                seen_ids[cid] = s_name
                seen_dirs[resolved_clip] = s_name
                resolved_by_split[s_name].append((entry, resolved_clip))

        return resolved_by_split

    def _build_window_samples(
        self,
        resolved_entries: dict[str, list[tuple[dict[str, Any], Path]]],
        align_bounds_to_k4: bool,
    ) -> list[WindowSample]:
        use_k4_bounds = align_bounds_to_k4 or self.context_frames == 4

        samples: list[WindowSample] = []
        for entry, clip_dir in resolved_entries.get(self.split, []):
            frames: list[str] = entry["frames"]
            n_frames = len(frames)
            for stride in self.temporal_strides:
                q1, q2, q3 = stride // 4, stride // 2, (3 * stride) // 4
                start_min = stride if use_k4_bounds else 0
                start_max = n_frames - (2 * stride) if use_k4_bounds else n_frames - stride
                for i in range(start_min, start_max):
                    if self.context_frames == 2:
                        anchors: tuple[str, ...] = (frames[i], frames[i + stride])
                    else:
                        anchors = (
                            frames[i - stride],
                            frames[i],
                            frames[i + stride],
                            frames[i + 2 * stride],
                        )
                    targets = (frames[i + q1], frames[i + q2], frames[i + q3])
                    samples.append(
                        WindowSample(
                            clip_id=entry["clip_id"],
                            clip_dir=clip_dir,
                            anchor_files=anchors,
                            target_files=targets,
                            anchor_idx=i,
                        )
                    )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        anchor_imgs = [_load_rgb_float(sample.clip_dir / name) for name in sample.anchor_files]
        target_imgs = [_load_rgb_float(sample.clip_dir / name) for name in sample.target_files]

        ref_shape = anchor_imgs[0].shape
        for img in anchor_imgs[1:] + target_imgs:
            if img.shape != ref_shape:
                raise ValueError(
                    f"Inconsistent frame shapes in clip {sample.clip_id}: "
                    f"expected {ref_shape}, got {img.shape}"
                )

        h, w = ref_shape[:2]
        if self.patch_size is not None:
            ps = self.patch_size
            if h < ps or w < ps:
                raise ValueError(
                    f"Clip {sample.clip_id} resolution ({h}x{w}) is smaller than patch_size={ps}"
                )
            if self.augment:
                top = int(torch.randint(0, h - ps + 1, ()).item())
                left = int(torch.randint(0, w - ps + 1, ()).item())
            else:
                top = (h - ps) // 2
                left = (w - ps) // 2
            anchor_imgs = [img[top : top + ps, left : left + ps] for img in anchor_imgs]
            target_imgs = [img[top : top + ps, left : left + ps] for img in target_imgs]

        if self.augment:
            if float(torch.rand(()).item()) < 0.5:
                anchor_imgs = [np.ascontiguousarray(img[:, ::-1]) for img in anchor_imgs]
                target_imgs = [np.ascontiguousarray(img[:, ::-1]) for img in target_imgs]
            if float(torch.rand(()).item()) < 0.5:
                anchor_imgs = [np.ascontiguousarray(img[::-1, :]) for img in anchor_imgs]
                target_imgs = [np.ascontiguousarray(img[::-1, :]) for img in target_imgs]
            if float(torch.rand(()).item()) < 0.5:
                anchor_imgs = list(reversed(anchor_imgs))
                target_imgs = list(reversed(target_imgs))
            if anchor_imgs[0].shape[0] == anchor_imgs[0].shape[1]:
                k_rot = int(torch.randint(0, 4, ()).item()) % 4
                if k_rot > 0:
                    anchor_imgs = [
                        np.ascontiguousarray(np.rot90(img, k=k_rot, axes=(0, 1)))
                        for img in anchor_imgs
                    ]
                    target_imgs = [
                        np.ascontiguousarray(np.rot90(img, k=k_rot, axes=(0, 1)))
                        for img in target_imgs
                    ]

        anchors_tensor = torch.from_numpy(
            np.stack([np.transpose(img, (2, 0, 1)) for img in anchor_imgs], axis=0)
        ).float()
        targets_tensor = torch.from_numpy(
            np.stack([np.transpose(img, (2, 0, 1)) for img in target_imgs], axis=0)
        ).float()

        return {
            "anchors": anchors_tensor,
            "targets": targets_tensor,
            "clip_id": sample.clip_id,
            "anchor_idx": sample.anchor_idx,
        }


def shutdown_dataloader_workers(loader: DataLoader[Any] | None) -> None:
    """Shut down persistent DataLoader worker subprocesses cleanly if active."""
    if loader is None:
        return
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown):
            shutdown()
        loader._iterator = None
