"""Pretrained FILM (Frame Interpolation for Large Motion) adapter conforming to BaseFrameGenerator."""

from __future__ import annotations

import warnings
import zipfile
from pathlib import Path
from typing import Any

import torch

from dfg.models.base import (
    BaseFrameGenerator,
    ModelOutput,
    extract_central_pair,
    normalize_timesteps,
    pad_to_multiple,
    unpad,
)

FILM_CHECKPOINT_ALIASES: dict[str, tuple[str, str]] = {
    "film": ("jkawamoto/frame-interpolation-pytorch", "film_net_fp16.pt"),
    "film-fp16": ("jkawamoto/frame-interpolation-pytorch", "film_net_fp16.pt"),
    "film-fp32": ("jkawamoto/frame-interpolation-pytorch", "film_net_fp32.pt"),
}


def is_film_alias(spec: str | Path) -> bool:
    """Return True if `spec` is one of the built-in HuggingFace FILM checkpoint aliases."""
    return str(spec).strip().lower() in FILM_CHECKPOINT_ALIASES


def is_torchscript_archive(path: str | Path) -> bool:
    """Return True if `path` is a PyTorch TorchScript zip archive (distinguished from state dicts)."""
    candidate = Path(path)
    if not candidate.is_file() or not zipfile.is_zipfile(candidate):
        return False
    try:
        with zipfile.ZipFile(candidate, "r") as zf:
            names = zf.namelist()
    except zipfile.BadZipFile:
        return False
    return any(
        name == "constants.pkl" or name.endswith("/constants.pkl") or "/code/" in name
        for name in names
    )


def resolve_film_checkpoint_path(source: str | Path = "film") -> Path:
    """Resolve a built-in FILM alias (via HuggingFace Hub cache) or local TorchScript `.pt` path."""
    key = str(source).strip().lower()
    if key in FILM_CHECKPOINT_ALIASES:
        from huggingface_hub import hf_hub_download

        repo_id, filename = FILM_CHECKPOINT_ALIASES[key]
        return Path(hf_hub_download(repo_id=repo_id, filename=filename))

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"FILM checkpoint not found: {source}")
    return path


class FILMNet(BaseFrameGenerator):
    """BaseFrameGenerator wrapper around Google Research's multi-scale FILM interpolator."""

    arch: str = "film"
    supports_arbitrary_t: bool = True
    supports_flow: bool = False

    def __init__(
        self,
        script_module: torch.jit.ScriptModule,
        *,
        context_frames: int = 2,
    ) -> None:
        super().__init__(context_frames=context_frames, base_channels=None)
        self.net = script_module

    def _runtime_dtype(self) -> torch.dtype:
        for tensor in self.net.parameters():
            if tensor.is_floating_point():
                return tensor.dtype
        for buf in self.net.buffers():
            if buf.is_floating_point():
                return buf.dtype
        return torch.float32

    def to(self, *args: Any, **kwargs: Any) -> FILMNet:  # type: ignore[override]
        result = super().to(*args, **kwargs)
        # CPU PyTorch kernels reject float16 conv/grid_sample ops on many builds; promote safely.
        target_dev = next(
            (t.device for t in (*result.parameters(), *result.buffers())),
            torch.device("cpu"),
        )
        if target_dev.type == "cpu" and result._runtime_dtype() == torch.float16:
            result.net.float()
        return result

    def _forward_pair_padded(
        self,
        p0: torch.Tensor,
        p1: torch.Tensor,
        t_vec: torch.Tensor,
    ) -> torch.Tensor:
        work_dtype = self._runtime_dtype()
        dt = t_vec.to(device=p0.device, dtype=work_dtype).reshape(-1, 1)
        # TorchScript fp16 FILM weights fail under external bf16 autocast unless autocast is disabled.
        with torch.amp.autocast(p0.device.type, enabled=False):
            out = self.net(p0.to(dtype=work_dtype), p1.to(dtype=work_dtype), dt)
        return out.float().clamp(0.0, 1.0)

    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: Any = None,
    ) -> ModelOutput:
        del cached_context
        self._validate_padded_anchors(padded_anchors)
        i0, i1 = extract_central_pair(padded_anchors)
        # FILM's 7-level pyramid requires 128-aligned spatial dims beyond BaseFrameGenerator's 64.
        pair_128, orig_hw = pad_to_multiple(torch.stack([i0, i1], dim=1), multiple=128)
        frame = self._forward_pair_padded(pair_128[:, 0], pair_128[:, 1], t)
        frame = unpad(frame, orig_hw)
        return ModelOutput(frames=frame.unsqueeze(1))

    def predict_interval(
        self,
        anchors: torch.Tensor,
        timesteps: tuple[float, ...] = (0.25, 0.5, 0.75),
    ) -> ModelOutput:
        """Predict 4x frames via Google FILM's recursive t=0.5 bisection (0.5 -> 0.25, 0.75)."""
        if not timesteps:
            raise ValueError("timesteps must be non-empty")
        self._validate_anchors(anchors)
        if len(timesteps) == 3 and all(
            abs(float(a) - float(b)) < 1e-6
            for a, b in zip(timesteps, (0.25, 0.5, 0.75), strict=True)
        ):
            i0, i1 = extract_central_pair(anchors)
            pair_128, orig_hw = pad_to_multiple(torch.stack([i0, i1], dim=1), multiple=128)
            p0, p1 = pair_128[:, 0], pair_128[:, 1]
            t_mid = normalize_timesteps(0.5, p0.shape[0], p0.device, torch.float32)
            f50 = self._forward_pair_padded(p0, p1, t_mid)
            f25 = self._forward_pair_padded(p0, f50, t_mid)
            f75 = self._forward_pair_padded(f50, p1, t_mid)
            frames = unpad(torch.stack([f25, f50, f75], dim=1), orig_hw)
            return ModelOutput(frames=frames)

        return super().predict_interval(anchors, timesteps=timesteps)


def load_film_model(
    source: str | Path = "film",
    *,
    device: torch.device | str | None = None,
    context_frames: int = 2,
) -> FILMNet:
    """Load pretrained TorchScript FILM weights from an alias or local `.pt` file."""
    path = resolve_film_checkpoint_path(source)
    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        script_module = torch.jit.load(str(path), map_location=target_device)

    model = FILMNet(script_module, context_frames=context_frames)
    model = model.to(target_device)
    model.eval()
    model.requires_grad_(False)
    return model
