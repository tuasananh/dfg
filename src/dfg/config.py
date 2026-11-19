"""Typed configuration schema and YAML loader with inheritance and dot-path overrides."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

ArchName = Literal["flavr", "ifnet", "emavfi"]
SUPPORTED_ARCHS: tuple[ArchName, ...] = ("flavr", "ifnet", "emavfi")
VALID_CONTEXT_FRAMES: frozenset[int] = frozenset({2, 4})
_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"name", "model", "data", "loss", "train"})


def is_strict_int(value: Any) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite int/float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass
class ModelConfig:
    """Architecture selection and capacity parameters."""

    arch: ArchName = "ifnet"
    context_frames: int = 4
    base_channels: int | None = None

    def validate(self) -> None:
        if self.arch not in SUPPORTED_ARCHS:
            raise ValueError(f"Unsupported arch: {self.arch!r}; expected one of {SUPPORTED_ARCHS}")
        if (
            not is_strict_int(self.context_frames)
            or self.context_frames not in VALID_CONTEXT_FRAMES
        ):
            raise ValueError(f"context_frames must be int 2 or 4, got {self.context_frames!r}")
        if self.base_channels is not None and (
            not is_strict_int(self.base_channels) or self.base_channels <= 0
        ):
            raise ValueError(f"base_channels must be a positive int, got {self.base_channels!r}")


@dataclass
class DataConfig:
    """Dataset manifest, patch crop size, and temporal sampling settings."""

    manifest_path: str = "data/gopro/manifest.json"
    patch_size: int = 256
    temporal_stride: int = 4
    temporal_strides: list[int] | None = None
    num_workers: int = 4
    augment: bool = True

    def validate(self) -> None:
        if not isinstance(self.manifest_path, str) or not self.manifest_path.strip():
            raise ValueError("manifest_path must be a non-empty string")
        if not is_strict_int(self.patch_size) or self.patch_size <= 0 or self.patch_size % 64 != 0:
            raise ValueError(
                f"patch_size must be a positive integer multiple of 64, got {self.patch_size!r}"
            )
        if (
            not is_strict_int(self.temporal_stride)
            or self.temporal_stride < 4
            or self.temporal_stride % 4 != 0
        ):
            raise ValueError(
                f"temporal_stride must be a positive integer multiple of 4, got {self.temporal_stride!r}"
            )
        if self.temporal_strides is not None:
            if not isinstance(self.temporal_strides, list) or not self.temporal_strides:
                raise ValueError(
                    f"temporal_strides must be a non-empty list of multiples of 4, got {self.temporal_strides!r}"
                )
            for s in self.temporal_strides:
                if not is_strict_int(s) or s < 4 or s % 4 != 0:
                    raise ValueError(
                        f"Every temporal_strides entry must be a positive integer multiple of 4, got {s!r}"
                    )
        if not is_strict_int(self.num_workers) or self.num_workers < 0:
            raise ValueError(
                f"num_workers must be a non-negative integer, got {self.num_workers!r}"
            )
        if not isinstance(self.augment, bool):
            raise ValueError(f"augment must be a bool, got {self.augment!r}")


@dataclass
class LossConfig:
    """Unified composite loss weights and hyperparameters."""

    charbonnier_weight: float = 1.0
    laplacian_weight: float = 0.5
    perceptual_weight: float = 0.05
    style_weight: float = 0.0
    charbonnier_eps: float = 1e-3
    laplacian_levels: int = 4
    perceptual_net: str = "vgg"

    def validate(self, patch_size: int = 256) -> None:
        for name, val in (
            ("charbonnier_weight", self.charbonnier_weight),
            ("laplacian_weight", self.laplacian_weight),
            ("perceptual_weight", self.perceptual_weight),
            ("style_weight", self.style_weight),
        ):
            if not _is_finite_number(val) or val < 0.0:
                raise ValueError(f"{name} must be a finite number >= 0, got {val!r}")
        if (
            self.charbonnier_weight
            + self.laplacian_weight
            + self.perceptual_weight
            + self.style_weight
        ) <= 0.0:
            raise ValueError("At least one composite loss weight must be > 0")
        if not _is_finite_number(self.charbonnier_eps) or self.charbonnier_eps <= 0.0:
            raise ValueError(f"charbonnier_eps must be > 0, got {self.charbonnier_eps!r}")
        if not is_strict_int(self.laplacian_levels) or self.laplacian_levels <= 0:
            raise ValueError(f"laplacian_levels must be >= 1, got {self.laplacian_levels!r}")
        if (2**self.laplacian_levels + 1) > patch_size:
            raise ValueError(
                f"2**laplacian_levels + 1 ({2**self.laplacian_levels + 1}) exceeds patch_size ({patch_size})"
            )
        if not isinstance(self.perceptual_net, str) or self.perceptual_net not in {"vgg", "alex"}:
            raise ValueError(f"perceptual_net must be 'vgg' or 'alex', got {self.perceptual_net!r}")


@dataclass
class TrainConfig:
    """Optimization, precision, checkpointing, and logging parameters."""

    seed: int = 42
    epochs: int = 40
    batch_size: int = 4
    grad_accum_steps: int = 2
    lr: float = 2e-4
    min_lr: float = 1e-6
    warmup_epochs: int = 2
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    amp_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    train_all_timesteps: bool = False
    val_every: int = 1
    log_every: int = 25
    output_dir: str = "runs/default"
    max_train_batches: int | None = None
    max_val_batches: int | None = None

    def validate(self) -> None:
        if not is_strict_int(self.seed) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}")
        if not is_strict_int(self.epochs) or self.epochs <= 0:
            raise ValueError(f"epochs must be a positive integer, got {self.epochs!r}")
        if not is_strict_int(self.batch_size) or self.batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size!r}")
        if not is_strict_int(self.grad_accum_steps) or self.grad_accum_steps <= 0:
            raise ValueError(
                f"grad_accum_steps must be a positive integer, got {self.grad_accum_steps!r}"
            )
        if not _is_finite_number(self.lr) or self.lr <= 0.0:
            raise ValueError(f"lr must be a finite float > 0, got {self.lr!r}")
        if not _is_finite_number(self.min_lr) or self.min_lr < 0.0 or self.min_lr > self.lr:
            raise ValueError(f"min_lr must satisfy 0 <= min_lr <= lr, got {self.min_lr!r}")
        if (
            not is_strict_int(self.warmup_epochs)
            or self.warmup_epochs < 0
            or self.warmup_epochs > self.epochs
        ):
            raise ValueError(
                f"warmup_epochs must satisfy 0 <= warmup_epochs <= epochs, got {self.warmup_epochs!r}"
            )
        if not _is_finite_number(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay!r}")
        if not _is_finite_number(self.grad_clip_norm) or self.grad_clip_norm <= 0.0:
            raise ValueError(f"grad_clip_norm must be > 0, got {self.grad_clip_norm!r}")
        if self.amp_dtype not in {"bf16", "fp16", "fp32"}:
            raise ValueError(f"Unsupported amp_dtype: {self.amp_dtype!r}")
        if not isinstance(self.train_all_timesteps, bool):
            raise ValueError(f"train_all_timesteps must be bool, got {self.train_all_timesteps!r}")
        if not is_strict_int(self.val_every) or self.val_every <= 0:
            raise ValueError(f"val_every must be >= 1, got {self.val_every!r}")
        if not is_strict_int(self.log_every) or self.log_every <= 0:
            raise ValueError(f"log_every must be >= 1, got {self.log_every!r}")
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be a non-empty string")
        for opt_name, opt_val in (
            ("max_train_batches", self.max_train_batches),
            ("max_val_batches", self.max_val_batches),
        ):
            if opt_val is not None and (not is_strict_int(opt_val) or opt_val <= 0):
                raise ValueError(f"{opt_name} must be a positive int or None, got {opt_val!r}")


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration combining model, data, loss, and training."""

    name: str = "dfg_experiment"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Experiment name must be a non-empty string")
        self.model.validate()
        self.data.validate()
        self.loss.validate(patch_size=self.data.patch_size)
        self.train.validate()

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, source: str = "<dict>") -> ExperimentConfig:
        """Construct and validate an ExperimentConfig from a raw nested dictionary."""
        if not isinstance(raw, dict):
            raise ValueError(f"Expected config mapping in {source}, got {type(raw).__name__}")
        unknown_keys = sorted(set(raw.keys()) - _ALLOWED_TOP_LEVEL_KEYS)
        if unknown_keys:
            raise ValueError(f"Unknown top-level config key(s): {unknown_keys}")

        sections: dict[str, dict[str, Any]] = {}
        for section in ("model", "data", "loss", "train"):
            if section not in raw:
                sections[section] = {}
            else:
                sec_val = raw[section]
                if not isinstance(sec_val, dict):
                    raise ValueError(
                        f"Config section {section!r} must be a mapping, got {type(sec_val).__name__}"
                    )
                sections[section] = sec_val

        try:
            cfg = cls(
                name=raw.get("name", "dfg_experiment"),
                model=ModelConfig(**sections["model"]),
                data=DataConfig(**sections["data"]),
                loss=LossConfig(**sections["loss"]),
                train=TrainConfig(**sections["train"]),
            )
        except TypeError as exc:
            raise ValueError(f"Invalid config field in {source}: {exc}") from exc

        cfg.validate()
        return cfg


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override mapping into a copy of base mapping."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if not isinstance(key, str):
            raise ValueError(f"Config mapping keys must be strings, got {type(key).__name__}")
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _expand_dot_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    """Expand flat dot-separated keys (e.g. {'train.lr': 1e-4}) into nested dicts."""
    expanded: dict[str, Any] = {}
    for key, value in overrides.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Override key must be a non-empty string, got {key!r}")
        if "." not in key:
            existing = expanded.get(key)
            if isinstance(value, dict):
                if isinstance(existing, dict):
                    expanded[key] = _deep_merge(existing, value)
                elif key in expanded:
                    raise ValueError(f"Conflicting override for key {key!r}")
                else:
                    expanded[key] = copy.deepcopy(value)
            elif isinstance(existing, dict):
                raise ValueError(f"Conflicting override for key {key!r}")
            else:
                expanded[key] = copy.deepcopy(value)
            continue

        parts = key.split(".")
        if any(not part for part in parts):
            raise ValueError(f"Invalid dot-path override key: {key!r}")
        cursor = expanded
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if nxt is None:
                nxt = {}
                cursor[part] = nxt
            elif not isinstance(nxt, dict):
                raise ValueError(f"Conflicting dot-path override at {part!r} in {key!r}")
            cursor = nxt
        leaf = parts[-1]
        if isinstance(value, dict) and isinstance(cursor.get(leaf), dict):
            cursor[leaf] = _deep_merge(cursor[leaf], value)
        else:
            cursor[leaf] = copy.deepcopy(value)
    return expanded


def _load_raw_yaml(path: Path, _visited: set[Path] | None = None) -> dict[str, Any]:
    """Load YAML mapping recursively, resolving relative _base_ inheritance with cycle detection."""
    resolved = path.resolve()
    visited = set() if _visited is None else _visited
    if resolved in visited:
        raise ValueError(f"Circular _base_ inheritance detected involving {resolved}")
    visited = visited | {resolved}

    try:
        with resolved.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
    except OSError as exc:
        raise OSError(f"Failed to read config {resolved}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in {resolved}: {exc}") from exc

    raw: dict[str, Any]
    if loaded is None:
        raw = {}
    elif isinstance(loaded, dict):
        raw = loaded
    else:
        raise ValueError(f"Expected YAML mapping in {resolved}, got {type(loaded).__name__}")

    for k in raw:
        if not isinstance(k, str):
            raise ValueError(f"YAML keys in {resolved} must be strings, got {type(k).__name__}")

    if "_base_" in raw:
        base_rel = raw.pop("_base_")
        if not isinstance(base_rel, str) or not base_rel.strip():
            raise ValueError(f"_base_ in {resolved} must be a non-empty relative path string")
        base_candidate = Path(base_rel)
        if base_candidate.is_absolute():
            raise ValueError(f"_base_ in {resolved} must be a relative path, got {base_rel!r}")
        base_path = (resolved.parent / base_candidate).resolve()
        try:
            base_raw = _load_raw_yaml(base_path, _visited=visited)
        except Exception as exc:
            raise type(exc)(f"While resolving _base_ {base_rel!r} from {resolved}: {exc}") from exc
        raw = _deep_merge(base_raw, raw)

    return raw


def merge_raw_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load raw YAML with `_base_` inheritance and optional dot-path overrides without validating."""
    raw = _load_raw_yaml(Path(path))
    if overrides:
        expanded_overrides = _expand_dot_overrides(overrides)
        raw = _deep_merge(raw, expanded_overrides)
    return raw


def expand_dot_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    """Expand flat dot-separated keys (e.g. {'train.lr': 1e-4}) into nested dicts."""
    return _expand_dot_overrides(overrides)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Load an ExperimentConfig from YAML with optional _base_ inheritance and dot-path overrides."""
    raw = merge_raw_config(path, overrides=overrides)
    return ExperimentConfig.from_dict(raw, source=str(path))
