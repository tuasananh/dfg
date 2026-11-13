"""Mixed-precision (bf16/fp16) training loop with warmup+cosine LR, TensorBoard, and resume."""

from __future__ import annotations

import contextlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dfg.config import ExperimentConfig, load_config
from dfg.data.dataset import HighFPSSequenceDataset
from dfg.losses.composite import CompositeLoss, PerceptualLoss
from dfg.models import build_model, count_parameters
from dfg.models.base import BaseFrameGenerator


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


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_batch_psnr(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, int]:
    """Compute summed per-frame PSNR (dB) and frame count over clamped [0, 1] tensors."""
    pred_f = pred.float().clamp(0.0, 1.0)
    target_f = target.float().clamp(0.0, 1.0)
    if pred_f.ndim == 5:
        b, n, c, h, w = pred_f.shape
        pred_f = pred_f.reshape(b * n, c, h, w)
        target_f = target_f.reshape(b * n, c, h, w)
    mse = (pred_f - target_f).square().mean(dim=(-3, -2, -1)).clamp_min(1e-10)
    psnr = -10.0 * torch.log10(mse)
    return float(psnr.sum().item()), int(psnr.numel())


def _build_adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Create AdamW splitting 2D+ weight tensors from biases/norms/1D embeddings."""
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
        decay_span = max(1, total - warmup)
        progress = float(step - warmup) / float(decay_span)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python stdlib RNG cleanly inside DataLoader worker subprocesses."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    """Save checkpoint via temporary file + atomic rename to prevent corruption."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target_path)


class Trainer:
    """End-to-end trainer managing AMP bf16/fp16, accum steps, validation, TB, and checkpoints."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        device: torch.device | None = None,
        eval_lpips: bool = True,
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eval_lpips = eval_lpips
        seed_everything(cfg.train.seed)

        self.output_dir = Path(cfg.train.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "config.yaml").write_text(
            yaml.safe_dump(cfg.to_dict(), sort_keys=False),
            encoding="utf-8",
        )

        self.train_loader, self.val_loader = self._build_dataloaders()
        self.model: BaseFrameGenerator = build_model(
            arch=cfg.model.arch,
            context_frames=cfg.model.context_frames,
            base_channels=cfg.model.base_channels,
        ).to(self.device)
        self.criterion = CompositeLoss(cfg.loss).to(self.device)

        self._val_lpips: PerceptualLoss | None = None
        if self.eval_lpips:
            if self.criterion.perceptual is not None:
                self._val_lpips = self.criterion.perceptual
            else:
                self._val_lpips = PerceptualLoss(net=cfg.loss.perceptual_net).to(self.device)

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

    def _build_dataloaders(self) -> tuple[DataLoader[Any], DataLoader[Any] | None]:
        cfg = self.cfg
        train_ds = HighFPSSequenceDataset(
            manifest_path=cfg.data.manifest_path,
            split="train",
            context_frames=cfg.model.context_frames,
            temporal_stride=cfg.data.temporal_stride,
            patch_size=cfg.data.patch_size,
            augment=cfg.data.augment,
            align_bounds_to_k4=True,
        )
        if len(train_ds) == 0:
            raise ValueError(f"Training split is empty for manifest {cfg.data.manifest_path}")

        pin = self.device.type == "cuda"
        num_workers = cfg.data.num_workers
        persist = num_workers > 0 and cfg.train.epochs > 2
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=persist,
            worker_init_fn=_seed_worker if num_workers > 0 else None,
            drop_last=len(train_ds) >= cfg.train.batch_size,
            generator=torch.Generator().manual_seed(cfg.train.seed),
        )

        val_ds = HighFPSSequenceDataset(
            manifest_path=cfg.data.manifest_path,
            split="val",
            context_frames=cfg.model.context_frames,
            temporal_stride=cfg.data.temporal_stride,
            patch_size=cfg.data.patch_size,
            augment=False,
            align_bounds_to_k4=True,
        )
        val_loader = (
            DataLoader(
                val_ds,
                batch_size=cfg.train.batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin,
                persistent_workers=persist,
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
        """Restore model, optimizer, scheduler, GradScaler, metrics, and RNG states."""
        ckpt_path = Path(resume_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_cfg = ckpt.get("config", {})
        ckpt_model = ckpt_cfg.get("model", {})
        if ckpt_model:
            if ckpt_model.get("arch") != self.cfg.model.arch:
                raise ValueError(
                    f"Checkpoint arch {ckpt_model.get('arch')!r} != config {self.cfg.model.arch!r}"
                )
            if ckpt_model.get("context_frames") != self.cfg.model.context_frames:
                raise ValueError(
                    f"Checkpoint K={ckpt_model.get('context_frames')} != config K={self.cfg.model.context_frames}"
                )

        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        if self.scaler.is_enabled() and "scaler_state" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state"])

        self.start_epoch = int(ckpt["epoch"]) + 1
        self.global_step = int(ckpt["global_step"])
        self.best_psnr = float(ckpt.get("best_psnr", float("-inf")))
        self.best_lpips = float(ckpt.get("best_lpips", float("inf")))
        self.history = list(ckpt.get("history", []))

        rng = ckpt.get("rng_state")
        if isinstance(rng, dict):
            if "python" in rng:
                random.setstate(rng["python"])
            if "numpy" in rng:
                np.random.set_state(rng["numpy"])
            if "torch_cpu" in rng and isinstance(rng["torch_cpu"], torch.Tensor):
                torch.set_rng_state(rng["torch_cpu"])
            cuda_rng = rng.get("torch_cuda")
            if (
                torch.cuda.is_available()
                and isinstance(cuda_rng, list)
                and len(cuda_rng) == torch.cuda.device_count()
            ):
                torch.cuda.set_rng_state_all(cuda_rng)

    def _build_checkpoint_payload(self, epoch: int) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "best_psnr": self.best_psnr,
            "best_lpips": self.best_lpips,
            "history": self.history,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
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

    def _train_epoch(self, epoch: int, writer: SummaryWriter) -> dict[str, float]:
        self.model.train()
        accum = self.cfg.train.grad_accum_steps
        max_batches = self.batches_per_epoch

        running_totals: dict[str, float] = {
            "loss/total": 0.0,
            "loss/charbonnier": 0.0,
            "loss/laplacian": 0.0,
            "loss/perceptual": 0.0,
        }
        processed_batches = 0
        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(self.train_loader):
            if batch_idx >= max_batches:
                break

            anchors = batch["anchors"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)

            # Determine exact micro-batch divisor for current accumulation window (tail-safe).
            window_start = (batch_idx // accum) * accum
            window_size = min(accum, max_batches - window_start)

            with self._autocast_ctx():
                pred, gt = self._compute_batch_prediction(anchors, targets)
                loss, components = self.criterion(pred, gt)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch={epoch} step={self.global_step}: {loss.item()}"
                )

            scaled_loss = loss / float(window_size)
            self.scaler.scale(scaled_loss).backward()

            for k in running_totals:
                running_totals[k] += float(components.get(k, 0.0))
            processed_batches += 1

            is_step_boundary = ((batch_idx + 1) % accum == 0) or ((batch_idx + 1) == max_batches)
            if is_step_boundary:
                if self.cfg.train.grad_clip_norm > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.train.grad_clip_norm
                    )

                step_lr = float(self.optimizer.param_groups[0]["lr"])
                prev_scale = self.scaler.get_scale() if self.scaler.is_enabled() else 1.0
                self.scaler.step(self.optimizer)
                self.scaler.update()
                optimizer_stepped = (
                    not self.scaler.is_enabled() or self.scaler.get_scale() >= prev_scale
                )
                if optimizer_stepped:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                self.last_lr = step_lr

                if (
                    self.global_step == 1
                    or self.global_step % max(1, self.cfg.train.log_every) == 0
                ):
                    for k, val in components.items():
                        writer.add_scalar(f"train/{k.replace('loss/', '')}", val, self.global_step)
                    writer.add_scalar("train/lr", step_lr, self.global_step)

        denom = max(1, processed_batches)
        return {k: v / float(denom) for k, v in running_totals.items()}

    @torch.no_grad()
    def _validate_epoch(self, epoch: int, writer: SummaryWriter) -> dict[str, float]:
        if self.val_loader is None:
            return {}

        self.model.eval()
        total_loss = 0.0
        total_psnr = 0.0
        total_frames = 0
        total_lpips = 0.0
        lpips_batches = 0
        sample_grid: torch.Tensor | None = None

        max_val = self.cfg.train.max_val_batches
        for val_idx, batch in enumerate(self.val_loader):
            if max_val is not None and val_idx >= max_val:
                break

            anchors = batch["anchors"].to(self.device, non_blocking=True)
            targets = batch["targets"].to(self.device, non_blocking=True)

            with self._autocast_ctx():
                out = self.model.predict_interval(anchors, timesteps=(0.25, 0.5, 0.75))
                val_loss, _ = self.criterion(out.frames, targets)

            if not torch.isfinite(out.frames).all() or not torch.isfinite(val_loss):
                raise RuntimeError(f"Non-finite validation output/loss at epoch={epoch}")

            batch_psnr_sum, batch_frame_cnt = compute_batch_psnr(out.frames, targets)
            total_psnr += batch_psnr_sum
            total_frames += batch_frame_cnt
            total_loss += float(val_loss.detach().item()) * float(batch_frame_cnt)

            if self._val_lpips is not None:
                lpips_val = self._val_lpips(out.frames, targets)
                total_lpips += float(lpips_val.detach().item()) * float(batch_frame_cnt)
                lpips_batches += batch_frame_cnt

            if sample_grid is None:
                gt_row = torch.cat(list(targets[0].detach().float().clamp(0.0, 1.0).cpu()), dim=-1)
                pr_row = torch.cat(
                    list(out.frames[0].detach().float().clamp(0.0, 1.0).cpu()), dim=-1
                )
                sample_grid = torch.cat((gt_row, pr_row), dim=-2)

        if total_frames == 0:
            return {}

        avg_psnr = total_psnr / float(total_frames)
        avg_loss = total_loss / float(total_frames)
        metrics: dict[str, float] = {"val/psnr": avg_psnr, "val/loss": avg_loss}
        writer.add_scalar("val/psnr", avg_psnr, epoch)
        writer.add_scalar("val/loss", avg_loss, epoch)

        if self._val_lpips is not None and lpips_batches > 0:
            avg_lpips = total_lpips / float(lpips_batches)
            metrics["val/lpips"] = avg_lpips
            writer.add_scalar("val/lpips", avg_lpips, epoch)

        if sample_grid is not None:
            writer.add_image("val/gt_top_vs_pred_bottom", sample_grid, global_step=epoch)

        return metrics

    def run(
        self,
        resume_from: str | Path | None = None,
        stop_after_epoch: int | None = None,
    ) -> TrainResult:
        """Execute training loop up to `stop_after_epoch` or `cfg.train.epochs`."""
        if resume_from is not None:
            self.load_checkpoint(resume_from)

        target_epoch = (
            min(self.cfg.train.epochs, stop_after_epoch)
            if stop_after_epoch is not None
            else self.cfg.train.epochs
        )
        last_ckpt = self.output_dir / "last.pt"
        best_psnr_ckpt = self.output_dir / "best_psnr.pt"
        best_lpips_ckpt = self.output_dir / "best_lpips.pt"

        tb_dir = self.output_dir / "tb"
        writer = SummaryWriter(log_dir=str(tb_dir))
        try:
            for epoch in range(self.start_epoch, target_epoch + 1):
                t0 = time.perf_counter()
                train_metrics = self._train_epoch(epoch, writer)

                val_metrics: dict[str, float] = {}
                should_val = self.val_loader is not None and (
                    epoch % self.cfg.train.val_every == 0 or epoch == target_epoch
                )
                if should_val:
                    val_metrics = self._validate_epoch(epoch, writer)

                elapsed = time.perf_counter() - t0
                epoch_record: dict[str, float] = {
                    "epoch": float(epoch),
                    "global_step": float(self.global_step),
                    "lr": self.last_lr,
                    "epoch_sec": elapsed,
                    **train_metrics,
                    **val_metrics,
                }
                self.history.append(epoch_record)

                val_psnr = val_metrics.get("val/psnr")
                improved_psnr = val_psnr is not None and val_psnr > self.best_psnr
                if improved_psnr:
                    self.best_psnr = float(val_psnr)

                val_lpips = val_metrics.get("val/lpips")
                improved_lpips = val_lpips is not None and val_lpips < self.best_lpips
                if improved_lpips:
                    self.best_lpips = float(val_lpips)

                payload = self._build_checkpoint_payload(epoch)
                _atomic_torch_save(payload, last_ckpt)
                if improved_psnr:
                    _atomic_torch_save(payload, best_psnr_ckpt)
                if improved_lpips:
                    _atomic_torch_save(payload, best_lpips_ckpt)

                writer.flush()
        finally:
            writer.close()

        effective_last = last_ckpt
        if not effective_last.is_file() and resume_from is not None:
            effective_last = Path(resume_from)

        summary = {
            "name": self.cfg.name,
            "arch": self.cfg.model.arch,
            "context_frames": self.cfg.model.context_frames,
            "params": count_parameters(self.model),
            "epochs_completed": len(self.history),
            "global_step": self.global_step,
            "best_psnr": self.best_psnr if math.isfinite(self.best_psnr) else None,
            "best_lpips": self.best_lpips if math.isfinite(self.best_lpips) else None,
            "history": self.history,
        }
        (self.output_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

        return TrainResult(
            output_dir=self.output_dir,
            epochs_completed=len(self.history),
            global_step=self.global_step,
            best_psnr=self.best_psnr,
            best_lpips=self.best_lpips,
            last_checkpoint=effective_last,
            best_psnr_checkpoint=best_psnr_ckpt if best_psnr_ckpt.is_file() else None,
            best_lpips_checkpoint=best_lpips_ckpt if best_lpips_ckpt.is_file() else None,
            history=self.history,
        )


def train_from_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
    resume_from: str | Path | None = None,
    device: torch.device | None = None,
    eval_lpips: bool = True,
) -> TrainResult:
    """Load `config_path` with optional dot overrides and execute training."""
    cfg = load_config(config_path, overrides=overrides)
    trainer = Trainer(cfg=cfg, device=device, eval_lpips=eval_lpips)
    return trainer.run(resume_from=resume_from)
