"""Mixed-precision (bf16/fp16) training loop with warmup+cosine LR, TensorBoard, and resume."""

from __future__ import annotations

import contextlib
import json
import math
import os
import pickle
import random
import shutil
import signal
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

from dfg.config import ExperimentConfig, is_strict_int, load_config
from dfg.data.dataset import HighFPSSequenceDataset, shutdown_dataloader_workers
from dfg.losses.composite import CompositeLoss, PerceptualLoss, compute_batch_psnr
from dfg.models import build_model, count_parameters
from dfg.models.base import BaseFrameGenerator

_LOSS_KEYS: tuple[str, ...] = (
    "loss/total",
    "loss/charbonnier",
    "loss/laplacian",
    "loss/perceptual",
    "loss/style",
)
_REQUIRED_CKPT_KEYS: frozenset[str] = frozenset(
    {"epoch", "global_step", "model_state", "optimizer_state", "scheduler_state", "config"}
)


@dataclass
class TrainResult:
    """Summary returned at the end of a training run."""

    output_dir: Path
    epochs_completed: int
    global_step: int
    best_psnr: float
    best_lpips: float
    last_checkpoint: Path
    best_psnr_checkpoint: Path | None
    best_lpips_checkpoint: Path | None
    history: list[dict[str, float]]
    interrupted: bool = False
    already_complete: bool = False
    resumed_from: Path | None = None
    target_epochs: int = 0


class _InterruptGuard:
    """Handle SIGINT/SIGTERM cleanly and defer interruption across atomic checkpoint saves."""

    def __init__(self) -> None:
        self._active = threading.current_thread() is threading.main_thread()
        self._prev_handlers: dict[int, Any] = {}
        self._defer_depth = 0
        self._pending = False
        self._count = 0

    def _on_signal(self, _signum: int, _frame: Any) -> None:
        self._count += 1
        if self._defer_depth > 0 and self._count == 1:
            self._pending = True
            return
        raise KeyboardInterrupt

    def __enter__(self) -> _InterruptGuard:
        if not self._active:
            return self
        sig_nums = [signal.SIGINT]
        sigterm = getattr(signal, "SIGTERM", None)
        if sigterm is not None:
            sig_nums.append(sigterm)
        for sig in sig_nums:
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._on_signal)
        return self

    def __exit__(self, *_exc: object) -> None:
        for sig, prev in self._prev_handlers.items():
            if prev is not None:
                signal.signal(sig, prev)
        self._prev_handlers.clear()

    @contextlib.contextmanager
    def defer(self) -> Iterator[None]:
        """Defer the first interrupt signal until checkpoint persistence completes."""
        self._defer_depth += 1
        exc_raised = False
        try:
            yield
        except BaseException:
            exc_raised = True
            raise
        finally:
            self._defer_depth -= 1
            if self._defer_depth == 0 and self._pending:
                self._pending = False
                if not exc_raised:
                    raise KeyboardInterrupt


def _clean_run_artifacts(output_dir: Path) -> None:
    """Remove prior trainer checkpoints, summaries, and TensorBoard logs for a fresh run."""
    for filename in (
        "last.pt",
        "best_psnr.pt",
        "best_lpips.pt",
        "train_summary.json",
        "config.yaml",
    ):
        (output_dir / filename).unlink(missing_ok=True)
    tb_dir = output_dir / "tb"
    if tb_dir.is_symlink() or tb_dir.is_file():
        tb_dir.unlink()
    elif tb_dir.is_dir():
        shutil.rmtree(tb_dir)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(_worker_id: int) -> None:
    """Seed NumPy and Python stdlib RNG cleanly inside DataLoader worker subprocesses."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _build_adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Create AdamW splitting 2D+ weight tensors from biases/norms/embeddings."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or "slot_embed" in name
            or "rel_pos_bias" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr)


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    lr: float,
    min_lr: float,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create per-optimizer-step linear warmup + cosine annealing schedule down to `min_lr`."""
    min_factor = min(1.0, max(0.0, float(min_lr) / float(lr))) if lr > 0 else 0.0
    total = max(1, total_steps)
    warmup = min(total, max(0, warmup_steps))

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            alpha = float(step + 1) / float(warmup)
            return min_factor + (1.0 - min_factor) * alpha
        if step >= total:
            return min_factor
        if warmup > 0:
            decay_span = max(1, total - warmup)
            progress = min(1.0, float(step - warmup + 1) / float(decay_span))
        else:
            progress = min(1.0, float(step) / float(max(1, total - 1))) if total > 1 else 0.0
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    """Save PyTorch checkpoint via unique temporary file + atomic rename."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target_path.parent, prefix=f".{target_path.stem}.", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(text: str, target_path: Path) -> None:
    """Write text file via unique temporary file + atomic rename."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target_path.parent, prefix=f".{target_path.stem}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        tmp_path.replace(target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copy(src_path: Path, dst_path: Path) -> None:
    """Copy a checkpoint file atomically into `dst_path` via a unique temp file."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst_path.parent, prefix=f".{dst_path.stem}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with src_path.open("rb") as src_handle, os.fdopen(fd, "wb") as dst_handle:
            shutil.copyfileobj(src_handle, dst_handle)
        tmp_path.replace(dst_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _format_overall_metrics(best_psnr: float, best_lpips: float) -> str:
    """Render concise best-so-far validation metrics for the overall epoch progress bar."""
    parts: list[str] = []
    if math.isfinite(best_psnr):
        parts.append(f"best PSNR={best_psnr:.2f}dB")
    if math.isfinite(best_lpips):
        parts.append(f"best LPIPS={best_lpips:.4f}")
    return " ".join(parts) if parts else "training..."


def _format_epoch_log(
    epoch: int,
    target_epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    lr: float,
    elapsed_sec: float,
) -> str:
    """Format a compact single-line per-epoch summary string."""
    width = max(2, len(str(target_epoch)))
    parts = [
        f"[bold cyan]Epoch {epoch:0{width}d}/{target_epoch:0{width}d}[/bold cyan]",
        f"loss={train_metrics.get('loss/total', 0.0):.4f}",
    ]
    if "val/loss" in val_metrics:
        parts.append(f"val_loss={val_metrics['val/loss']:.4f}")
    if "val/psnr" in val_metrics:
        parts.append(f"val_psnr={val_metrics['val/psnr']:.2f}dB")
    if "val/lpips" in val_metrics:
        parts.append(f"val_lpips={val_metrics['val/lpips']:.4f}")
    parts.append(f"lr={lr:.2e}")
    parts.append(f"{elapsed_sec:.1f}s")
    return " | ".join(parts)


def _build_training_progress(
    *, enabled: bool, console: Console | None = None
) -> tuple[Progress, Console]:
    """Create a Rich multi-bar Progress instance bound to stderr (or a custom Console)."""
    prog_console = console if console is not None else Console(stderr=True)
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=28),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("/"),
        TimeRemainingColumn(),
        TextColumn("{task.fields[metrics]}"),
        console=prog_console,
        transient=True,
        disable=not enabled,
        refresh_per_second=4,
    )
    return progress, prog_console


class Trainer:
    """End-to-end trainer managing AMP bf16/fp16, accum steps, validation, TB, and resume."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        device: torch.device | None = None,
        eval_lpips: bool = True,
        show_progress: bool | None = None,
        progress_console: Console | None = None,
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        from dfg.engine.inferencer import resolve_device

        self.device = resolve_device(device)
        self.eval_lpips = eval_lpips
        self.show_progress = show_progress
        self._progress_console = progress_console
        seed_everything(cfg.train.seed)

        self.output_dir = Path(cfg.train.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._train_generator = torch.Generator().manual_seed(cfg.train.seed)
        self.train_loader, self.val_loader = self._build_dataloaders()

        self.model: BaseFrameGenerator = build_model(
            arch=cfg.model.arch,
            context_frames=cfg.model.context_frames,
            base_channels=cfg.model.base_channels,
        ).to(self.device)
        self.criterion = CompositeLoss(cfg.loss).to(self.device)

        # Avoid pinning standalone VGG16 on CUDA during training if perceptual_weight == 0.
        self._standalone_val_lpips: PerceptualLoss | None = None
        if self.eval_lpips and self.val_loader is not None and self.criterion.perceptual is None:
            self._standalone_val_lpips = PerceptualLoss(net=cfg.loss.perceptual_net)

        self.amp_enabled, self.amp_dtype, self.scaler = self._configure_amp()
        self.optimizer = _build_adamw(
            self.model, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )

        batches_per_epoch = len(self.train_loader)
        if cfg.train.max_train_batches is not None:
            batches_per_epoch = min(batches_per_epoch, cfg.train.max_train_batches)
        if batches_per_epoch <= 0:
            raise ValueError("Training dataloader yielded 0 batches")
        self.batches_per_epoch = batches_per_epoch

        optim_steps_per_epoch = math.ceil(batches_per_epoch / cfg.train.grad_accum_steps)
        total_optim_steps = max(1, cfg.train.epochs * optim_steps_per_epoch)
        warmup_steps = round(cfg.train.warmup_epochs * optim_steps_per_epoch)
        self.scheduler = _build_warmup_cosine_scheduler(
            self.optimizer,
            lr=cfg.train.lr,
            min_lr=cfg.train.min_lr,
            total_steps=total_optim_steps,
            warmup_steps=warmup_steps,
        )

        self.start_epoch = 1
        self.global_step = 0
        self.best_psnr = float("-inf")
        self.best_lpips = float("inf")
        self.last_lr = float(cfg.train.lr)
        self.history: list[dict[str, float]] = []
        self._resumed_from: Path | None = None

    def _build_dataloaders(self) -> tuple[DataLoader[Any], DataLoader[Any] | None]:
        cfg = self.cfg
        train_ds = HighFPSSequenceDataset(
            manifest_path=cfg.data.manifest_path,
            split="train",
            context_frames=cfg.model.context_frames,
            temporal_stride=cfg.data.temporal_stride,
            temporal_strides=cfg.data.temporal_strides,
            patch_size=cfg.data.patch_size,
            augment=cfg.data.augment,
            align_bounds_to_k4=True,
            allow_empty=False,
        )
        pin = self.device.type == "cuda"
        num_workers = cfg.data.num_workers
        persist_train = num_workers > 0 and cfg.train.epochs > 2
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=persist_train,
            worker_init_fn=_seed_worker if num_workers > 0 else None,
            drop_last=len(train_ds) >= cfg.train.batch_size,
            generator=self._train_generator,
        )

        val_ds = HighFPSSequenceDataset(
            manifest_path=cfg.data.manifest_path,
            split="val",
            context_frames=cfg.model.context_frames,
            temporal_stride=cfg.data.temporal_stride,
            patch_size=cfg.data.patch_size,
            augment=False,
            align_bounds_to_k4=True,
            allow_empty=True,
        )
        val_loader_ds: Dataset[Any] = val_ds
        if len(val_ds) > 0:
            by_clip: dict[str, list[int]] = {}
            for idx, sample in enumerate(val_ds.samples):
                by_clip.setdefault(sample.clip_id, []).append(idx)
            clip_queues = list(by_clip.values())
            max_q = max((len(q) for q in clip_queues), default=0)
            interleaved = [q[pos] for pos in range(max_q) for q in clip_queues if pos < len(q)]
            if len(interleaved) == len(val_ds):
                val_loader_ds = Subset(val_ds, interleaved)

        persist_val = num_workers > 0 and cfg.train.epochs > 2 and cfg.train.val_every == 1
        val_loader = (
            DataLoader(
                val_loader_ds,
                batch_size=cfg.train.batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin,
                persistent_workers=persist_val,
                worker_init_fn=_seed_worker if num_workers > 0 else None,
                drop_last=False,
            )
            if len(val_ds) > 0
            else None
        )
        return train_loader, val_loader

    def _configure_amp(self) -> tuple[bool, torch.dtype | None, torch.amp.GradScaler]:
        amp_mode = self.cfg.train.amp_dtype.lower()
        if self.device.type != "cuda" or amp_mode in {"fp32", "none"}:
            return False, None, torch.amp.GradScaler(self.device.type, enabled=False)
        if amp_mode == "bf16":
            if torch.cuda.is_bf16_supported():
                return True, torch.bfloat16, torch.amp.GradScaler("cuda", enabled=False)
            return True, torch.float16, torch.amp.GradScaler("cuda", enabled=True)
        if amp_mode == "fp16":
            return True, torch.float16, torch.amp.GradScaler("cuda", enabled=True)
        raise ValueError(f"Unsupported amp_dtype {self.cfg.train.amp_dtype!r}")

    def _autocast_ctx(self) -> contextlib.AbstractContextManager[Any]:
        if self.amp_enabled and self.amp_dtype is not None:
            return torch.amp.autocast(self.device.type, dtype=self.amp_dtype)
        return contextlib.nullcontext()

    def load_checkpoint(self, resume_path: str | Path) -> None:
        """Validate schema/model compatibility and restore full training & RNG state."""
        ckpt_path = Path(resume_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")

        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except (
            EOFError,
            RuntimeError,
            ValueError,
            OSError,
            pickle.UnpicklingError,
            zipfile.BadZipFile,
            UnicodeDecodeError,
        ) as exc:
            raise ValueError(
                f"Checkpoint {ckpt_path} could not be loaded ({exc}); "
                "pass fresh=True (--fresh) to start a new run."
            ) from exc

        if not isinstance(ckpt, dict) or not _REQUIRED_CKPT_KEYS.issubset(ckpt.keys()):
            missing = (
                sorted(_REQUIRED_CKPT_KEYS - set(ckpt.keys())) if isinstance(ckpt, dict) else []
            )
            raise ValueError(
                f"Invalid checkpoint structure in {ckpt_path}; missing keys: {missing}"
            )

        ckpt_cfg = ckpt["config"]
        ckpt_model = ckpt_cfg.get("model") if isinstance(ckpt_cfg, dict) else None
        if not isinstance(ckpt_model, dict) or not ckpt_model:
            raise ValueError(f"Checkpoint {ckpt_path} is missing config.model metadata")

        if ckpt_model.get("arch") != self.cfg.model.arch:
            raise ValueError(
                f"Checkpoint arch {ckpt_model.get('arch')!r} != config {self.cfg.model.arch!r}. "
                "Use a matching config/output directory or pass fresh=True (--fresh)."
            )
        if ckpt_model.get("context_frames") != self.cfg.model.context_frames:
            raise ValueError(
                f"Checkpoint K={ckpt_model.get('context_frames')} != config K={self.cfg.model.context_frames}. "
                "Use a matching config/output directory or pass fresh=True (--fresh)."
            )
        if ckpt_model.get("base_channels") != self.cfg.model.base_channels:
            raise ValueError(
                f"Checkpoint base_channels={ckpt_model.get('base_channels')!r} "
                f"!= config {self.cfg.model.base_channels!r}. "
                "Use a matching config/output directory or pass fresh=True (--fresh)."
            )

        ckpt_epoch = int(ckpt["epoch"])
        if ckpt_epoch > self.cfg.train.epochs:
            raise ValueError(
                f"Checkpoint epoch {ckpt_epoch} exceeds configured train.epochs={self.cfg.train.epochs}. "
                f"Pass fresh=True (--fresh) to restart or set epochs >= {ckpt_epoch}."
            )

        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        ckpt_train = ckpt_cfg.get("train") if isinstance(ckpt_cfg, dict) else None
        if (
            isinstance(ckpt_train, dict)
            and ckpt_train.get("epochs") != self.cfg.train.epochs
            and self.scheduler.last_epoch > 0
        ):
            # Re-align optimizer LR with the extended total-epoch cosine schedule.
            for group, base_lr, lr_fn in zip(
                self.optimizer.param_groups,
                self.scheduler.base_lrs,
                self.scheduler.lr_lambdas,
                strict=True,
            ):
                group["lr"] = base_lr * lr_fn(self.scheduler.last_epoch)
        if self.scaler.is_enabled() and ckpt.get("scaler_state"):
            self.scaler.load_state_dict(ckpt["scaler_state"])

        self.start_epoch = ckpt_epoch + 1
        self.global_step = int(ckpt["global_step"])
        self.best_psnr = float(ckpt.get("best_psnr", float("-inf")))
        self.best_lpips = float(ckpt.get("best_lpips", float("inf")))
        self.history = list(ckpt.get("history", []))
        if "last_lr" in ckpt:
            self.last_lr = float(ckpt["last_lr"])
        elif self.history:
            self.last_lr = float(self.history[-1].get("lr", self.cfg.train.lr))
        else:
            self.last_lr = float(self.optimizer.param_groups[0]["lr"])

        rng = ckpt.get("rng_state")
        if isinstance(rng, dict):
            if "python" in rng:
                random.setstate(rng["python"])
            if "numpy" in rng:
                np.random.set_state(rng["numpy"])
            if "torch_cpu" in rng and isinstance(rng["torch_cpu"], torch.Tensor):
                torch.set_rng_state(rng["torch_cpu"])
            if "train_loader" in rng and isinstance(rng["train_loader"], torch.Tensor):
                self._train_generator.set_state(rng["train_loader"])
            cuda_rng = rng.get("torch_cuda")
            if (
                torch.cuda.is_available()
                and isinstance(cuda_rng, list)
                and len(cuda_rng) == torch.cuda.device_count()
            ):
                torch.cuda.set_rng_state_all(cuda_rng)

        self._resumed_from = ckpt_path.resolve()

    def _build_checkpoint_payload(
        self,
        epoch: int,
        *,
        history: list[dict[str, float]] | None = None,
        best_psnr: float | None = None,
        best_lpips: float | None = None,
    ) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "best_psnr": self.best_psnr if best_psnr is None else best_psnr,
            "best_lpips": self.best_lpips if best_lpips is None else best_lpips,
            "last_lr": self.last_lr,
            "history": self.history if history is None else history,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "train_loader": self._train_generator.get_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "config": self.cfg.to_dict(),
        }

    def _compute_batch_prediction(
        self, anchors: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.model.supports_arbitrary_t and not self.cfg.train.train_all_timesteps:
            bsz = anchors.shape[0]
            idx = torch.randint(0, 3, (bsz,), device=anchors.device)
            t_vals = (idx.to(dtype=torch.float32) + 1.0) * 0.25
            out = self.model.predict_at_t(anchors, t_vals)
            gt = targets[torch.arange(bsz, device=anchors.device), idx].unsqueeze(1)
            return out.frames, gt

        out = self.model.predict_interval(anchors, timesteps=(0.25, 0.5, 0.75))
        return out.frames, targets

    def _optimizer_step(
        self, window_totals: dict[str, float], window_count: int, writer: SummaryWriter
    ) -> None:
        if self.cfg.train.grad_clip_norm > 0.0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip_norm)

        step_lr = float(self.optimizer.param_groups[0]["lr"])
        prev_scale = self.scaler.get_scale() if self.scaler.is_enabled() else 1.0
        self.scaler.step(self.optimizer)
        self.scaler.update()
        optimizer_stepped = not self.scaler.is_enabled() or self.scaler.get_scale() >= prev_scale
        self.optimizer.zero_grad(set_to_none=True)

        if not optimizer_stepped:
            return

        self.scheduler.step()
        self.global_step += 1
        self.last_lr = step_lr

        if self.global_step == 1 or self.global_step % max(1, self.cfg.train.log_every) == 0:
            denom = float(max(1, window_count))
            for key, total in window_totals.items():
                writer.add_scalar(
                    f"train/{key.replace('loss/', '')}", float(total) / denom, self.global_step
                )
            writer.add_scalar("train/lr", step_lr, self.global_step)

    def _train_epoch(
        self,
        epoch: int,
        writer: SummaryWriter,
        progress: Progress | None = None,
        step_task: TaskID | None = None,
    ) -> dict[str, float]:
        self.model.train()
        accum = self.cfg.train.grad_accum_steps
        max_batches = self.batches_per_epoch

        running_totals = dict.fromkeys(_LOSS_KEYS, 0.0)
        window_totals = dict.fromkeys(_LOSS_KEYS, 0.0)
        window_count = 0
        processed_batches = 0
        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(self.train_loader):
            if batch_idx >= max_batches:
                break

            anchors = batch["anchors"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)

            window_start = (batch_idx // accum) * accum
            window_size = min(accum, max_batches - window_start)

            with self._autocast_ctx():
                pred, gt = self._compute_batch_prediction(anchors, targets)
                loss, components = self.criterion(pred, gt)

            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(
                    f"Non-finite training loss at epoch={epoch} step={self.global_step}: {loss_val}"
                )

            scaled_loss = loss / float(window_size)
            self.scaler.scale(scaled_loss).backward()
            del anchors, targets, pred, gt, loss, scaled_loss

            for key in _LOSS_KEYS:
                val = float(components.get(key, 0.0))
                running_totals[key] += val
                window_totals[key] += val
            window_count += 1
            processed_batches += 1

            is_step_boundary = ((batch_idx + 1) % accum == 0) or ((batch_idx + 1) == max_batches)
            if is_step_boundary:
                self._optimizer_step(window_totals, window_count, writer)
                window_totals = dict.fromkeys(_LOSS_KEYS, 0.0)
                window_count = 0

            if progress is not None and step_task is not None:
                avg_total = running_totals["loss/total"] / float(processed_batches)
                cur_lr = float(self.optimizer.param_groups[0]["lr"])
                progress.update(
                    step_task,
                    advance=1,
                    metrics=f"loss={avg_total:.4f} lr={cur_lr:.2e}",
                )

        denom = float(max(1, processed_batches))
        return {k: v / denom for k, v in running_totals.items()}

    def _eval_lpips_chunked(
        self, lpips_mod: PerceptualLoss, frames: torch.Tensor, targets: torch.Tensor
    ) -> float:
        """Compute LPIPS per timestep slice to limit float32 VGG16 peak VRAM."""
        n_steps = frames.shape[1]
        step_sum = 0.0
        for idx in range(n_steps):
            val = lpips_mod(frames[:, idx], targets[:, idx])
            step_sum += float(val.detach().item())
        return step_sum / float(max(1, n_steps))

    @torch.no_grad()
    def _validate_epoch(
        self,
        epoch: int,
        writer: SummaryWriter,
        progress: Progress | None = None,
        step_task: TaskID | None = None,
    ) -> dict[str, float]:
        if self.val_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        total_psnr = 0.0
        total_frames = 0
        total_lpips = 0.0
        lpips_frames = 0
        sample_grid: torch.Tensor | None = None

        lpips_moved = False
        if self._standalone_val_lpips is not None:
            self._standalone_val_lpips.to(self.device)
            lpips_moved = True

        try:
            max_val = self.cfg.train.max_val_batches
            for val_idx, batch in enumerate(self.val_loader):
                if max_val is not None and val_idx >= max_val:
                    break

                anchors = batch["anchors"].to(self.device, non_blocking=True)
                targets = batch["targets"].to(self.device, non_blocking=True)

                with self._autocast_ctx():
                    out = self.model.predict_interval(anchors, timesteps=(0.25, 0.5, 0.75))
                    frames = out.frames
                    del out, anchors
                    val_loss, val_components = self.criterion(frames, targets)

                if not torch.isfinite(frames).all() or not torch.isfinite(val_loss):
                    raise RuntimeError(f"Non-finite validation output/loss at epoch={epoch}")

                batch_psnr_sum, batch_frame_cnt = compute_batch_psnr(frames, targets)
                total_psnr += batch_psnr_sum
                total_frames += batch_frame_cnt
                total_loss += float(val_loss.detach().item()) * float(batch_frame_cnt)

                if self.criterion.perceptual is not None:
                    total_lpips += float(val_components["loss/perceptual"]) * float(batch_frame_cnt)
                    lpips_frames += batch_frame_cnt
                elif self._standalone_val_lpips is not None:
                    lpips_val = self._eval_lpips_chunked(
                        self._standalone_val_lpips, frames, targets
                    )
                    total_lpips += lpips_val * float(batch_frame_cnt)
                    lpips_frames += batch_frame_cnt

                if sample_grid is None:
                    gt_row = torch.cat(
                        list(targets[0].detach().float().clamp(0.0, 1.0).cpu()), dim=-1
                    )
                    pr_row = torch.cat(
                        list(frames[0].detach().float().clamp(0.0, 1.0).cpu()), dim=-1
                    )
                    sample_grid = torch.cat((gt_row, pr_row), dim=-2)

                del frames, targets, val_loss

                if progress is not None and step_task is not None and total_frames > 0:
                    cur_psnr = total_psnr / float(total_frames)
                    progress.update(step_task, advance=1, metrics=f"psnr={cur_psnr:.2f}dB")
        finally:
            if lpips_moved and self._standalone_val_lpips is not None:
                self._standalone_val_lpips.to("cpu")
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        if total_frames == 0:
            return {}

        avg_psnr = total_psnr / float(total_frames)
        avg_loss = total_loss / float(total_frames)
        metrics: dict[str, float] = {"val/psnr": avg_psnr, "val/loss": avg_loss}
        writer.add_scalar("val/psnr", avg_psnr, epoch)
        writer.add_scalar("val/loss", avg_loss, epoch)

        if lpips_frames > 0:
            avg_lpips = total_lpips / float(lpips_frames)
            metrics["val/lpips"] = avg_lpips
            writer.add_scalar("val/lpips", avg_lpips, epoch)

        if sample_grid is not None:
            writer.add_image("val/gt_top_vs_pred_bottom", sample_grid, global_step=epoch)

        return metrics

    def _save_epoch_checkpoints(
        self,
        epoch: int,
        val_metrics: dict[str, float],
        history_entry: dict[str, float],
        last_ckpt: Path,
        best_psnr_ckpt: Path,
        best_lpips_ckpt: Path,
    ) -> None:
        val_psnr = val_metrics.get("val/psnr")
        improved_psnr = (
            val_psnr is not None and math.isfinite(val_psnr) and val_psnr > self.best_psnr
        )
        next_best_psnr = (
            float(val_psnr) if improved_psnr and val_psnr is not None else self.best_psnr
        )

        val_lpips = val_metrics.get("val/lpips")
        improved_lpips = (
            val_lpips is not None and math.isfinite(val_lpips) and val_lpips < self.best_lpips
        )
        next_best_lpips = (
            float(val_lpips) if improved_lpips and val_lpips is not None else self.best_lpips
        )

        next_history = [*self.history, history_entry]
        payload = self._build_checkpoint_payload(
            epoch,
            history=next_history,
            best_psnr=next_best_psnr,
            best_lpips=next_best_lpips,
        )
        # Persist last.pt atomically before mutating in-memory epoch/history state.
        _atomic_torch_save(payload, last_ckpt)
        self.history.append(history_entry)
        self.best_psnr = next_best_psnr
        self.best_lpips = next_best_lpips

        if improved_psnr:
            _atomic_torch_save(payload, best_psnr_ckpt)
        if improved_lpips:
            _atomic_torch_save(payload, best_lpips_ckpt)

    def _materialize_resumed_artifacts(
        self, last_ckpt: Path, best_psnr_ckpt: Path, best_lpips_ckpt: Path
    ) -> None:
        """Ensure resumed output_dir holds self-contained checkpoints even across directories."""
        if self._resumed_from is None:
            return
        if self._resumed_from != last_ckpt.resolve() and self._resumed_from.is_file():
            _atomic_copy(self._resumed_from, last_ckpt)
        src_dir = self._resumed_from.parent
        out_dir = self.output_dir.resolve()
        for src_name, dst_path in (
            ("best_psnr.pt", best_psnr_ckpt),
            ("best_lpips.pt", best_lpips_ckpt),
        ):
            src_candidate = src_dir / src_name
            if src_dir != out_dir and src_candidate.is_file():
                _atomic_copy(src_candidate, dst_path)

    def _committed_epochs_count(self) -> int:
        return max(len(self.history), max(0, self.start_epoch - 1))

    def _write_summary(self, *, global_step: int | None = None) -> None:
        summary = {
            "name": self.cfg.name,
            "arch": self.cfg.model.arch,
            "context_frames": self.cfg.model.context_frames,
            "params": count_parameters(self.model),
            "epochs_completed": self._committed_epochs_count(),
            "global_step": self.global_step if global_step is None else int(global_step),
            "best_psnr": self.best_psnr if math.isfinite(self.best_psnr) else None,
            "best_lpips": self.best_lpips if math.isfinite(self.best_lpips) else None,
            "history": self.history,
        }
        _atomic_write_text(json.dumps(summary, indent=2), self.output_dir / "train_summary.json")

    def _shutdown_loaders(self) -> None:
        for loader in (self.train_loader, self.val_loader):
            with contextlib.suppress(Exception):
                shutdown_dataloader_workers(loader)

    def _resolve_resume_and_target(
        self,
        resume_from: str | Path | None,
        stop_after_epoch: int | None,
        *,
        fresh: bool,
        auto_resume: bool,
    ) -> tuple[int, bool, bool]:
        if stop_after_epoch is not None and (
            not is_strict_int(stop_after_epoch) or stop_after_epoch < 1
        ):
            raise ValueError(
                f"stop_after_epoch must be a positive int or None, got {stop_after_epoch!r}"
            )
        if fresh and resume_from is not None:
            raise ValueError("Cannot specify both fresh=True and resume_from.")

        last_ckpt = self.output_dir / "last.pt"
        if fresh:
            _clean_run_artifacts(self.output_dir)

        auto_resumed = False
        if resume_from is not None:
            self.load_checkpoint(resume_from)
        elif not fresh and auto_resume and last_ckpt.is_file():
            self.load_checkpoint(last_ckpt)
            auto_resumed = True

        target_epoch = (
            min(self.cfg.train.epochs, stop_after_epoch)
            if stop_after_epoch is not None
            else self.cfg.train.epochs
        )
        if stop_after_epoch is not None and target_epoch < (self.start_epoch - 1):
            raise ValueError(
                f"stop_after_epoch={stop_after_epoch} is behind resumed epoch {self.start_epoch - 1}"
            )

        already_complete = self._resumed_from is not None and self.start_epoch > target_epoch
        same_dir_resume = (
            self._resumed_from is not None
            and self._resumed_from.parent == self.output_dir.resolve()
        )
        return target_epoch, already_complete, auto_resumed or same_dir_resume

    def _build_train_result(
        self,
        *,
        last_ckpt: Path,
        best_psnr_ckpt: Path,
        best_lpips_ckpt: Path,
        target_epoch: int,
        global_step: int,
        interrupted: bool,
        already_complete: bool,
    ) -> TrainResult:
        return TrainResult(
            output_dir=self.output_dir,
            epochs_completed=self._committed_epochs_count(),
            global_step=global_step,
            best_psnr=self.best_psnr,
            best_lpips=self.best_lpips,
            last_checkpoint=last_ckpt,
            best_psnr_checkpoint=best_psnr_ckpt if best_psnr_ckpt.is_file() else None,
            best_lpips_checkpoint=best_lpips_ckpt if best_lpips_ckpt.is_file() else None,
            history=self.history,
            interrupted=interrupted,
            already_complete=already_complete,
            resumed_from=self._resumed_from,
            target_epochs=target_epoch,
        )

    def _run_epoch_loop(
        self,
        target_epoch: int,
        last_ckpt: Path,
        best_psnr_ckpt: Path,
        best_lpips_ckpt: Path,
        writer: SummaryWriter,
        guard: _InterruptGuard,
    ) -> None:
        bars_enabled = (
            sys.stderr.isatty() if self.show_progress is None else bool(self.show_progress)
        )
        emit_epoch_logs = self.show_progress is not False
        progress, prog_console = _build_training_progress(
            enabled=bars_enabled, console=self._progress_console
        )
        if self._resumed_from is not None and emit_epoch_logs:
            prog_console.print(
                f"[cyan]Resuming from {self._resumed_from} "
                f"(Epoch {self.start_epoch - 1}/{target_epoch} completed; "
                f"continuing from Epoch {self.start_epoch}).[/cyan]"
            )
        with guard, progress:
            epoch_task = progress.add_task(
                f"{self.cfg.model.arch} (K={self.cfg.model.context_frames})",
                total=target_epoch,
                completed=max(0, self.start_epoch - 1),
                metrics=_format_overall_metrics(self.best_psnr, self.best_lpips),
            )
            step_task = progress.add_task(
                f"Epoch {self.start_epoch}/{target_epoch} [train]",
                total=self.batches_per_epoch,
                completed=0,
                metrics="",
                visible=False,
            )

            for epoch in range(self.start_epoch, target_epoch + 1):
                t0 = time.perf_counter()
                init_lr = float(self.optimizer.param_groups[0]["lr"])
                progress.reset(
                    step_task,
                    total=self.batches_per_epoch,
                    completed=0,
                    description=f"Epoch {epoch}/{target_epoch} [train]",
                    metrics=f"lr={init_lr:.2e}",
                    visible=True,
                )
                train_metrics = self._train_epoch(
                    epoch, writer, progress=progress, step_task=step_task
                )

                val_metrics: dict[str, float] = {}
                should_val = self.val_loader is not None and (
                    epoch % self.cfg.train.val_every == 0 or epoch == target_epoch
                )
                if should_val and self.val_loader is not None:
                    val_total = len(self.val_loader)
                    if self.cfg.train.max_val_batches is not None:
                        val_total = min(val_total, self.cfg.train.max_val_batches)
                    progress.reset(
                        step_task,
                        total=max(1, val_total),
                        completed=0,
                        description=f"Epoch {epoch}/{target_epoch} [val]  ",
                        metrics="evaluating...",
                        visible=True,
                    )
                    val_metrics = self._validate_epoch(
                        epoch, writer, progress=progress, step_task=step_task
                    )

                elapsed = time.perf_counter() - t0
                history_entry = {
                    "epoch": float(epoch),
                    "global_step": float(self.global_step),
                    "lr": self.last_lr,
                    "epoch_sec": elapsed,
                    **train_metrics,
                    **val_metrics,
                }
                with guard.defer():
                    self._save_epoch_checkpoints(
                        epoch,
                        val_metrics,
                        history_entry,
                        last_ckpt,
                        best_psnr_ckpt,
                        best_lpips_ckpt,
                    )
                writer.flush()
                progress.update(
                    epoch_task,
                    advance=1,
                    metrics=_format_overall_metrics(self.best_psnr, self.best_lpips),
                )
                if emit_epoch_logs:
                    prog_console.print(
                        _format_epoch_log(
                            epoch,
                            target_epoch,
                            train_metrics,
                            val_metrics,
                            self.last_lr,
                            elapsed,
                        )
                    )

    def _load_model_weights(self, ckpt_path: Path) -> None:
        """Load model weights only (fresh optimizer/scheduler/epoch=1) for fine-tuning."""
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Init checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model_state" not in ckpt:
            raise ValueError(f"Init checkpoint {ckpt_path} is missing 'model_state'")
        ckpt_cfg = ckpt.get("config")
        ckpt_model = ckpt_cfg.get("model") if isinstance(ckpt_cfg, dict) else None
        if isinstance(ckpt_model, dict):
            if ckpt_model.get("arch") != self.cfg.model.arch:
                raise ValueError(
                    f"Init checkpoint arch {ckpt_model.get('arch')!r} != config {self.cfg.model.arch!r}."
                )
            if ckpt_model.get("context_frames") != self.cfg.model.context_frames:
                raise ValueError(
                    f"Init checkpoint K={ckpt_model.get('context_frames')} != config K={self.cfg.model.context_frames}."
                )
        self.model.load_state_dict(ckpt["model_state"])

    def run(
        self,
        resume_from: str | Path | None = None,
        stop_after_epoch: int | None = None,
        *,
        fresh: bool = False,
        auto_resume: bool = True,
        init_from: str | Path | None = None,
    ) -> TrainResult:
        """Execute training up to `stop_after_epoch` or `cfg.train.epochs`.

        Args:
            resume_from: Optional explicit checkpoint path to resume from.
            stop_after_epoch: Optional cap on the final epoch number to run.
            fresh: If True, remove existing run artifacts in `output_dir` and start at Epoch 1.
            auto_resume: If True and `resume_from` is None, resume from `output_dir/last.pt`
                when present.
            init_from: Optional checkpoint to load model weights from when starting a fresh
                fine-tuning run (ignored if resuming from `last.pt`).

        Returns:
            `TrainResult` including `interrupted`, `already_complete`, and `resumed_from` flags.
        """
        if init_from is not None and resume_from is not None:
            raise ValueError("Cannot specify both `init_from` and `resume_from`.")
        last_ckpt = self.output_dir / "last.pt"
        best_psnr_ckpt = self.output_dir / "best_psnr.pt"
        best_lpips_ckpt = self.output_dir / "best_lpips.pt"

        target_epoch, already_complete, skip_noop_writes = self._resolve_resume_and_target(
            resume_from, stop_after_epoch, fresh=fresh, auto_resume=auto_resume
        )
        if init_from is not None and self._resumed_from is None and not already_complete:
            self._load_model_weights(Path(init_from))
        if already_complete and skip_noop_writes:
            self._shutdown_loaders()
            summary_path = self.output_dir / "train_summary.json"
            if self._committed_epochs_count() > 0 and not summary_path.is_file():
                self._write_summary()
            return self._build_train_result(
                last_ckpt=last_ckpt,
                best_psnr_ckpt=best_psnr_ckpt,
                best_lpips_ckpt=best_lpips_ckpt,
                target_epoch=target_epoch,
                global_step=self.global_step,
                interrupted=False,
                already_complete=True,
            )

        _atomic_write_text(
            yaml.safe_dump(self.cfg.to_dict(), sort_keys=False),
            self.output_dir / "config.yaml",
        )

        writer: SummaryWriter | None = None
        interrupted = False
        guard = _InterruptGuard()
        try:
            self._materialize_resumed_artifacts(last_ckpt, best_psnr_ckpt, best_lpips_ckpt)
            if self.start_epoch <= target_epoch:
                writer = SummaryWriter(log_dir=str(self.output_dir / "tb"))
                self._run_epoch_loop(
                    target_epoch, last_ckpt, best_psnr_ckpt, best_lpips_ckpt, writer, guard
                )
        except KeyboardInterrupt:
            interrupted = True
            self.optimizer.zero_grad(set_to_none=True)
        finally:
            if writer is not None:
                writer.close()
            self._shutdown_loaders()
            if interrupted and self.device.type == "cuda":
                torch.cuda.empty_cache()

        committed_step = (
            (int(self.history[-1]["global_step"]) if self.history else 0)
            if interrupted
            else self.global_step
        )
        if not interrupted or self._committed_epochs_count() > 0:
            self._write_summary(global_step=committed_step)

        return self._build_train_result(
            last_ckpt=last_ckpt,
            best_psnr_ckpt=best_psnr_ckpt,
            best_lpips_ckpt=best_lpips_ckpt,
            target_epoch=target_epoch,
            global_step=committed_step,
            interrupted=interrupted,
            already_complete=already_complete,
        )


def train_from_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
    resume_from: str | Path | None = None,
    device: torch.device | None = None,
    eval_lpips: bool = True,
    show_progress: bool | None = None,
    *,
    fresh: bool = False,
    auto_resume: bool = True,
    init_from: str | Path | None = None,
) -> TrainResult:
    """Load `config_path` with optional dot overrides and execute training.

    Supports `fresh=True` to discard prior run artifacts in `output_dir`,
    `init_from=<ckpt>` for weights-only fine-tuning, and `auto_resume=True` (default)
    to continue automatically from `output_dir/last.pt`.
    """
    cfg = load_config(config_path, overrides=overrides)
    trainer = Trainer(
        cfg=cfg,
        device=device,
        eval_lpips=eval_lpips,
        show_progress=show_progress,
    )
    return trainer.run(
        resume_from=resume_from,
        fresh=fresh,
        auto_resume=auto_resume,
        init_from=init_from,
    )
