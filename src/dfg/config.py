"""Typed configuration schema and YAML loader with base inheritance."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

ArchName = Literal["flavr", "ifnet", "emavfi"]


@dataclass
class ModelConfig:
    arch: ArchName = "ifnet"
    context_frames: int = 4
    base_channels: int | None = None

    def validate(self) -> None:
        if self.arch not in {"flavr", "ifnet", "emavfi"}:
            raise ValueError(f"Unsupported arch: {self.arch!r}")
        if self.context_frames not in {2, 4}:
            raise ValueError(f"context_frames must be 2 or 4, got {self.context_frames}")


@dataclass
class DataConfig:
    manifest_path: str = "data/gopro/manifest.json"
    patch_size: int = 256
    temporal_stride: int = 4
    num_workers: int = 4
    augment: bool = True

    def validate(self) -> None:
        if self.patch_size <= 0 or self.patch_size % 64 != 0:
            raise ValueError(f"patch_size must be a positive multiple of 64, got {self.patch_size}")
        if self.temporal_stride < 4 or self.temporal_stride % 4 != 0:
            raise ValueError(
                f"temporal_stride must be a positive multiple of 4, got {self.temporal_stride}"
            )


@dataclass
class LossConfig:
    charbonnier_weight: float = 1.0
    laplacian_weight: float = 0.5
    perceptual_weight: float = 0.05
    charbonnier_eps: float = 1e-3
    laplacian_levels: int = 4
    perceptual_net: str = "vgg"


@dataclass
class TrainConfig:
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
        if self.amp_dtype not in {"bf16", "fp16", "fp32"}:
            raise ValueError(f"Unsupported amp_dtype: {self.amp_dtype!r}")
        if self.batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("batch_size and grad_accum_steps must be positive")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")


@dataclass
class ExperimentConfig:
    name: str = "dfg_experiment"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        self.model.validate()
        self.data.validate()
        self.train.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _load_raw_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    base_rel = raw.pop("_base_", None)
    if base_rel:
        base_path = (path.parent / base_rel).resolve()
        base_raw = _load_raw_yaml(base_path)
        raw = _deep_merge(base_raw, raw)
    return raw


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Load an ExperimentConfig from YAML with optional _base_ inheritance and dot-path overrides."""
    raw = _load_raw_yaml(Path(path).resolve())
    if overrides:
        raw = _deep_merge(raw, overrides)

    cfg = ExperimentConfig(
        name=raw.get("name", "dfg_experiment"),
        model=ModelConfig(**raw.get("model", {})),
        data=DataConfig(**raw.get("data", {})),
        loss=LossConfig(**raw.get("loss", {})),
        train=TrainConfig(**raw.get("train", {})),
    )
    cfg.validate()
    return cfg
