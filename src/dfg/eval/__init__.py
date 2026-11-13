"""Quantitative evaluation metrics, model profiling, and visualizers for dfg."""

from __future__ import annotations

from dfg.eval.metrics import (
    EvalMetrics,
    ModelProfile,
    compute_batch_psnr,
    compute_lpips,
    compute_psnr,
    compute_ssim,
    compute_temporal_flicker_error,
    evaluate_checkpoint,
    profile_model,
)
from dfg.eval.visualize import (
    draw_panel_banner,
    flow_to_rgb,
    render_comparison_grid_video,
    render_error_heatmap,
    render_error_heatmap_video,
    render_flow_video,
    write_benchmark_reports,
)

__all__ = [
    "EvalMetrics",
    "ModelProfile",
    "compute_batch_psnr",
    "compute_lpips",
    "compute_psnr",
    "compute_ssim",
    "compute_temporal_flicker_error",
    "draw_panel_banner",
    "evaluate_checkpoint",
    "flow_to_rgb",
    "profile_model",
    "render_comparison_grid_video",
    "render_error_heatmap",
    "render_error_heatmap_video",
    "render_flow_video",
    "write_benchmark_reports",
]
