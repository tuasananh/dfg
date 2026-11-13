"""Training and inference engines for Deep Frame Generation (dfg)."""

from __future__ import annotations

from dfg.engine.trainer import Trainer, TrainResult, train_from_config

__all__ = ["TrainResult", "Trainer", "train_from_config"]
