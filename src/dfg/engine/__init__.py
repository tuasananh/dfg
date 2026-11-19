"""Training and inference engines for Deep Frame Generation (dfg)."""

from __future__ import annotations

from dfg.engine.inferencer import (
    InterpolationResult,
    VideoSlowMoInferencer,
    autocast_context,
    build_tile_weight_2d,
    compute_scene_cut_score,
    compute_tile_grid,
    discover_run_checkpoints,
    estimate_total_frames,
    estimate_total_intervals,
    is_scene_cut,
    iter_context_windows,
    load_model_from_checkpoint,
    parse_tile_size,
    read_checkpoint_model_spec,
    release_model,
    suppress_static_background_bleed,
)
from dfg.engine.trainer import Trainer, TrainResult, train_from_config

__all__ = [
    "InterpolationResult",
    "TrainResult",
    "Trainer",
    "VideoSlowMoInferencer",
    "autocast_context",
    "build_tile_weight_2d",
    "compute_scene_cut_score",
    "compute_tile_grid",
    "discover_run_checkpoints",
    "estimate_total_frames",
    "estimate_total_intervals",
    "is_scene_cut",
    "iter_context_windows",
    "load_model_from_checkpoint",
    "parse_tile_size",
    "read_checkpoint_model_spec",
    "release_model",
    "suppress_static_background_bleed",
    "train_from_config",
]
