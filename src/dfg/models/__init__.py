"""Model registry and unified builder for FLAVR, IFNet, and EMA-VFI."""

from __future__ import annotations

from dfg.config import SUPPORTED_ARCHS, VALID_CONTEXT_FRAMES, ArchName, is_strict_int
from dfg.models.base import BaseFrameGenerator, ModelOutput, count_parameters
from dfg.models.emavfi import EMAVFINet
from dfg.models.film import (
    FILMNet,
    is_film_alias,
    is_torchscript_archive,
    load_film_model,
    resolve_film_checkpoint_path,
)
from dfg.models.flavr import FLAVRNet
from dfg.models.ifnet import IFNet

_MODEL_REGISTRY: dict[ArchName, type[BaseFrameGenerator]] = {
    "flavr": FLAVRNet,
    "ifnet": IFNet,
    "emavfi": EMAVFINet,
}


def build_model(
    arch: str,
    context_frames: int = 4,
    base_channels: int | None = None,
) -> BaseFrameGenerator:
    """Instantiate one of the 3 VFI architectures for K ∈ {2, 4} context frames."""
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch {arch!r}; expected one of {SUPPORTED_ARCHS}")
    if not is_strict_int(context_frames) or context_frames not in VALID_CONTEXT_FRAMES:
        raise ValueError(f"context_frames must be 2 or 4, got {context_frames!r}")
    if base_channels is not None and (not is_strict_int(base_channels) or base_channels <= 0):
        raise ValueError(f"base_channels must be a positive int or None, got {base_channels!r}")
    cls = _MODEL_REGISTRY[arch]  # type: ignore[index]
    return cls(context_frames=context_frames, base_channels=base_channels)


__all__ = [
    "BaseFrameGenerator",
    "EMAVFINet",
    "FILMNet",
    "FLAVRNet",
    "IFNet",
    "ModelOutput",
    "build_model",
    "count_parameters",
    "is_film_alias",
    "is_torchscript_archive",
    "load_film_model",
    "resolve_film_checkpoint_path",
]
