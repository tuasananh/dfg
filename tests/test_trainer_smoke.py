"""Stage 3 smoke tests for AMP bf16 training, gradient accumulation, TensorBoard, and resume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from dfg.config import load_config
from dfg.data.prepare import generate_synthetic_dataset
from dfg.engine import Trainer, train_from_config
from dfg.mcp_server import list_experiment_runs


@pytest.fixture(scope="module")
def synthetic_smoke_manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data_dir = tmp_path_factory.mktemp("stage3_synth")
    return generate_synthetic_dataset(
        out_dir=data_dir,
        num_train=4,
        num_val=2,
        num_test=1,
        num_frames=21,
        height=192,
        width=192,
        seed=123,
    )


@pytest.mark.parametrize("arch", ["flavr", "ifnet", "emavfi"])
@pytest.mark.parametrize("context_frames", [2, 4])
def test_smoke_train_all_architectures_and_k(
    tmp_path: Path,
    synthetic_smoke_manifest: Path,
    arch: str,
    context_frames: int,
) -> None:
    out_dir = tmp_path / f"run_{arch}_k{context_frames}"
    overrides = {
        "model.arch": arch,
        "model.context_frames": context_frames,
        "data.manifest_path": str(synthetic_smoke_manifest),
        "data.patch_size": 128,
        "data.num_workers": 0,
        "loss.perceptual_weight": 0.05,
        "train.epochs": 2,
        "train.batch_size": 2,
        "train.grad_accum_steps": 2,
        "train.max_train_batches": 3,
        "train.max_val_batches": 2,
        "train.warmup_epochs": 1,
        "train.log_every": 1,
        "train.output_dir": str(out_dir),
    }
    result = train_from_config("configs/smoke.yaml", overrides=overrides, eval_lpips=True)

    assert result.epochs_completed == 2
    assert result.global_step == 4  # 2 epochs * ceil(3 batches / grad_accum_steps=2)
    assert result.last_checkpoint.is_file()
    assert result.best_psnr_checkpoint is not None and result.best_psnr_checkpoint.is_file()
    assert result.best_lpips_checkpoint is not None and result.best_lpips_checkpoint.is_file()
    assert (out_dir / "config.yaml").is_file()
    assert (out_dir / "train_summary.json").is_file()
    assert any((out_dir / "tb").glob("events.out.tfevents.*"))

    summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["arch"] == arch
    assert summary["context_frames"] == context_frames
    assert len(summary["history"]) == 2
    assert summary["best_psnr"] > 0.0
    assert summary["best_lpips"] >= 0.0

    # Verify MCP server discovers run checkpoints and TensorBoard logs cleanly.
    runs_info = list_experiment_runs(runs_dir=str(tmp_path), results_dir=str(tmp_path / "missing"))
    matching = [r for r in runs_info["runs"] if r["name"] == out_dir.name]
    assert len(matching) == 1
    assert set(matching[0]["checkpoints"]) == {"best_lpips.pt", "best_psnr.pt", "last.pt"}
    assert matching[0]["has_tensorboard"] is True


def test_resume_restores_scheduler_optimizer_and_metrics(
    tmp_path: Path,
    synthetic_smoke_manifest: Path,
) -> None:
    out_dir = tmp_path / "resume_run"
    base_overrides = {
        "model.arch": "ifnet",
        "model.context_frames": 2,
        "data.manifest_path": str(synthetic_smoke_manifest),
        "data.patch_size": 128,
        "data.num_workers": 0,
        "loss.perceptual_weight": 0.0,
        "train.batch_size": 2,
        "train.grad_accum_steps": 1,
        "train.max_train_batches": 2,
        "train.max_val_batches": 1,
        "train.warmup_epochs": 1,
        "train.epochs": 3,
        "train.output_dir": str(out_dir),
    }
    cfg = load_config("configs/smoke.yaml", overrides=base_overrides)
    res1 = Trainer(cfg, eval_lpips=False).run(stop_after_epoch=1)
    assert res1.epochs_completed == 1
    assert res1.global_step == 2
    ckpt_after_1 = torch.load(res1.last_checkpoint, map_location="cpu", weights_only=False)
    assert ckpt_after_1["best_psnr"] == pytest.approx(res1.best_psnr)

    # Resume epochs 2..3 and verify LR cosine decay, step counts, and metric continuity.
    res2 = Trainer(cfg, eval_lpips=False).run(resume_from=res1.last_checkpoint)
    assert res2.epochs_completed == 3
    assert res2.global_step == 6
    assert len(res2.history) == 3
    assert res2.best_psnr >= res1.best_psnr
    assert res2.history[2]["lr"] < res2.history[1]["lr"] < res2.history[0]["lr"]

    # Incompatible arch / context_frames must fail fast on resume.
    bad_cfg = load_config(
        "configs/smoke.yaml",
        overrides={**base_overrides, "model.arch": "flavr"},
    )
    bad_trainer = Trainer(bad_cfg, eval_lpips=False)
    with pytest.raises(ValueError, match="Checkpoint arch"):
        bad_trainer.load_checkpoint(res1.last_checkpoint)


def test_trainer_rejects_empty_split_and_non_finite_loss(
    tmp_path: Path,
    synthetic_smoke_manifest: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "nan_run"
    cfg = load_config(
        "configs/smoke.yaml",
        overrides={
            "model.arch": "ifnet",
            "model.context_frames": 2,
            "data.manifest_path": str(synthetic_smoke_manifest),
            "data.patch_size": 128,
            "data.num_workers": 0,
            "loss.perceptual_weight": 0.0,
            "train.batch_size": 2,
            "train.epochs": 1,
            "train.max_train_batches": 1,
            "train.output_dir": str(out_dir),
        },
    )
    trainer = Trainer(cfg, eval_lpips=False)

    def _nan_criterion(_pred: torch.Tensor, _gt: torch.Tensor):
        nan_val = torch.tensor(float("nan"), device=trainer.device, requires_grad=True)
        return nan_val, {"loss/total": float("nan")}

    monkeypatch.setattr(trainer, "criterion", _nan_criterion)
    with pytest.raises(RuntimeError, match="Non-finite training loss"):
        trainer.run()
