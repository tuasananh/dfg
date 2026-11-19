"""Unified loss functions for fair multi-architecture VFI training."""

from dfg.losses.composite import (
    CharbonnierLoss,
    CompositeLoss,
    LaplacianPyramidLoss,
    PerceptualLoss,
    VGGStyleLoss,
)

__all__ = [
    "CharbonnierLoss",
    "CompositeLoss",
    "LaplacianPyramidLoss",
    "PerceptualLoss",
    "VGGStyleLoss",
]
