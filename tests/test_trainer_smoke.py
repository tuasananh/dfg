"""Stage 3 smoke tests for AMP bf16/fp16, grad accum, resume parity, empty splits, and VRAM."""

from __future__ import annotations

import copy
import io
import json
import os
import signal
from pathlib import Path

import pytest
import torch
from rich.console import Console

from dfg.config import load_config
from dfg.data.prepare import generate_synthetic_dataset
from dfg.engine import Trainer, train_from_config
from dfg.losses.composite import CompositeLoss
from dfg.mcp_server import list_experiment_runs
from dfg.models import build_model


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


def test_resume_exact_parity_cross_dir_and_guards(
    tmp_path: Path,
    synthetic_smoke_manifest: Path,
) -> None:
    full_dir = tmp_path / "full_3ep"
    part_dir = tmp_path / "part_3ep"
    base_overrides = {
        "model.arch": "flavr",
        "model.context_frames": 2,
        "data.manifest_path": str(synthetic_smoke_manifest),
        "data.patch_size": 128,
        "data.augment": False,
        "data.num_workers": 0,
        "loss.perceptual_weight": 0.0,
        "train.batch_size": 2,
        "train.grad_accum_steps": 1,
        "train.max_train_batches": 2,
        "train.max_val_batches": 1,
        "train.warmup_epochs": 1,
        "train.epochs": 3,
        "train.amp_dtype": "fp32",
    }

    cfg_full = load_config(
        "configs/smoke.yaml", overrides={**base_overrides, "train.output_dir": str(full_dir)}
    )
    res_full = Trainer(cfg_full, device=torch.device("cpu"), eval_lpips=True).run()

    cfg_part = load_config(
        "configs/smoke.yaml", overrides={**base_overrides, "train.output_dir": str(part_dir)}
    )
    res_ep1 = Trainer(cfg_part, device=torch.device("cpu"), eval_lpips=True).run(stop_after_epoch=1)
    assert res_ep1.epochs_completed == 1
    assert res_ep1.global_step == 2
    ckpt_ep1 = torch.load(res_ep1.last_checkpoint, map_location="cpu", weights_only=False)
    assert ckpt_ep1["best_psnr"] == pytest.approx(res_ep1.best_psnr)
    assert ckpt_ep1["best_lpips"] == pytest.approx(res_ep1.best_lpips)

    res_resumed = Trainer(cfg_part, device=torch.device("cpu"), eval_lpips=True).run(
        resume_from=res_ep1.last_checkpoint
    )
    assert res_resumed.epochs_completed == 3
    assert res_resumed.global_step == res_full.global_step == 6
    assert (
        res_resumed.history[2]["lr"] < res_resumed.history[1]["lr"] < res_resumed.history[0]["lr"]
    )

    state_full = torch.load(res_full.last_checkpoint, map_location="cpu", weights_only=False)[
        "model_state"
    ]
    state_res = torch.load(res_resumed.last_checkpoint, map_location="cpu", weights_only=False)[
        "model_state"
    ]
    for key in state_full:
        assert torch.allclose(state_full[key], state_res[key], atol=1e-6), f"Mismatch in {key}"

    # Verify cross-dir resume when epoch == epochs does not create empty TB events & keeps ckpts.
    cross_dir = tmp_path / "cross_dir_finished"
    cfg_cross = load_config(
        "configs/smoke.yaml", overrides={**base_overrides, "train.output_dir": str(cross_dir)}
    )
    res_cross = Trainer(cfg_cross, device=torch.device("cpu"), eval_lpips=True).run(
        resume_from=res_resumed.last_checkpoint
    )
    assert res_cross.already_complete
    assert res_cross.last_checkpoint == cross_dir / "last.pt"
    assert res_cross.last_checkpoint.is_file()
    assert res_cross.best_psnr_checkpoint == cross_dir / "best_psnr.pt"
    assert res_cross.best_psnr_checkpoint.is_file()
    assert not any((cross_dir / "tb").glob("events.out.tfevents.*"))

    # Incompatible arch / context_frames / base_channels / epochs must fail without overwriting config.yaml.
    orig_config_text = (part_dir / "config.yaml").read_text(encoding="utf-8")
    for key, bad_val in (
        ("model.arch", "ifnet"),
        ("model.context_frames", 4),
        ("model.base_channels", 32),
        ("train.epochs", 2),
    ):
        bad_cfg = load_config(
            "configs/smoke.yaml",
            overrides={**base_overrides, "train.output_dir": str(part_dir), key: bad_val},
        )
        with pytest.raises(ValueError, match="Checkpoint"):
            Trainer(bad_cfg, device=torch.device("cpu"), eval_lpips=False).run(
                resume_from=res_resumed.last_checkpoint
            )
    # Also verify auto-resume (resume_from=None) enforces the same guards on part_dir/last.pt.
    bad_auto_cfg = load_config(
        "configs/smoke.yaml",
        overrides={**base_overrides, "train.output_dir": str(part_dir), "model.arch": "ifnet"},
    )
    with pytest.raises(ValueError, match="Checkpoint"):
        Trainer(bad_auto_cfg, device=torch.device("cpu"), eval_lpips=False).run()
    assert (part_dir / "config.yaml").read_text(encoding="utf-8") == orig_config_text


def test_grad_accum_gradient_equivalence() -> None:
    torch.manual_seed(0)
    anchors = torch.rand(4, 2, 3, 64, 64)
    targets = torch.rand(4, 3, 3, 64, 64)
    cfg = load_config("configs/smoke.yaml", overrides={"loss.perceptual_weight": 0.0})
    criterion = CompositeLoss(cfg.loss)

    m_single = build_model("ifnet", context_frames=2)
    m_accum = copy.deepcopy(m_single)

    out_s = m_single.predict_interval(anchors)
    loss_s, _ = criterion(out_s.frames, targets)
    loss_s.backward()

    for micro in range(2):
        sl = slice(micro * 2, (micro + 1) * 2)
        out_a = m_accum.predict_interval(anchors[sl])
        loss_a, _ = criterion(out_a.frames, targets[sl])
        (loss_a / 2.0).backward()

    for (name, p_s), (_, p_a) in zip(
        m_single.named_parameters(), m_accum.named_parameters(), strict=True
    ):
        assert p_s.grad is not None and p_a.grad is not None, f"Missing grad on {name}"
        assert torch.allclose(p_s.grad, p_a.grad, atol=1e-5), f"Accum grad mismatch on {name}"


def test_empty_splits_workers_fp16_all_t_and_guards(
    tmp_path: Path,
    synthetic_smoke_manifest: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_payload = json.loads(synthetic_smoke_manifest.read_text(encoding="utf-8"))

    # Empty train split must raise ValueError.
    empty_train_manifest = tmp_path / "empty_train_manifest.json"
    bad_payload = copy.deepcopy(manifest_payload)
    bad_payload["root_dir"] = str(synthetic_smoke_manifest.parent)
    bad_payload["splits"]["train"] = []
    empty_train_manifest.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="No valid 4x samples found for split='train'"):
        load_cfg = load_config(
            "configs/smoke.yaml",
            overrides={
                "data.manifest_path": str(empty_train_manifest),
                "train.output_dir": str(tmp_path / "fail_train"),
            },
        )
        Trainer(load_cfg, eval_lpips=False)

    # Empty val split must cleanly set val_loader = None and train successfully with num_workers=2 + fp16.
    empty_val_manifest = tmp_path / "empty_val_manifest.json"
    val_empty_payload = copy.deepcopy(manifest_payload)
    val_empty_payload["root_dir"] = str(synthetic_smoke_manifest.parent)
    val_empty_payload["splits"]["val"] = []
    empty_val_manifest.write_text(json.dumps(val_empty_payload), encoding="utf-8")

    ok_dir = tmp_path / "empty_val_ok"
    res = train_from_config(
        "configs/smoke.yaml",
        overrides={
            "model.arch": "ifnet",
            "model.context_frames": 2,
            "data.manifest_path": str(empty_val_manifest),
            "data.patch_size": 128,
            "data.num_workers": 2,
            "loss.perceptual_weight": 0.0,
            "train.amp_dtype": "fp16",
            "train.train_all_timesteps": True,
            "train.epochs": 3,
            "train.batch_size": 2,
            "train.max_train_batches": 2,
            "train.output_dir": str(ok_dir),
        },
        eval_lpips=True,
    )
    assert res.epochs_completed == 3
    assert res.best_psnr_checkpoint is None
    assert res.best_lpips_checkpoint is None

    # Non-finite training loss raises RuntimeError immediately.
    nan_cfg = load_config(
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
            "train.output_dir": str(tmp_path / "nan_run"),
        },
    )
    trainer_nan = Trainer(nan_cfg, eval_lpips=False)

    def _nan_criterion(_pred: torch.Tensor, _gt: torch.Tensor):
        nan_val = torch.tensor(float("nan"), device=trainer_nan.device, requires_grad=True)
        return nan_val, {"loss/total": float("nan")}

    monkeypatch.setattr(trainer_nan, "criterion", _nan_criterion)
    with pytest.raises(RuntimeError, match="Non-finite training loss"):
        trainer_nan.run()


def test_rtx4080_emavfi_k4_full_patch_train_vram(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for RTX 4080 256x256 VRAM check")
    manifest_256 = generate_synthetic_dataset(
        out_dir=tmp_path / "synth_256",
        num_train=2,
        num_val=1,
        num_test=1,
        num_frames=17,
        height=256,
        width=256,
        seed=99,
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    res = train_from_config(
        "configs/experiments/emavfi_k4.yaml",
        overrides={
            "data.manifest_path": str(manifest_256),
            "data.patch_size": 256,
            "data.num_workers": 0,
            "train.epochs": 1,
            "train.batch_size": 4,
            "train.grad_accum_steps": 1,
            "train.max_train_batches": 2,
            "train.max_val_batches": 1,
            "train.warmup_epochs": 0,
            "train.output_dir": str(tmp_path / "vram_emavfi_k4"),
        },
        eval_lpips=True,
    )
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    assert res.epochs_completed == 1
    assert peak_mb < 5500.0, f"Peak VRAM {peak_mb:.1f} MB exceeded 5500 MB budget"


def test_trainer_progress_bar_and_quiet_modes(
    tmp_path: Path,
    synthetic_smoke_manifest: Path,
) -> None:
    buf = io.StringIO()
    term_console = Console(file=buf, force_terminal=True, width=140)
    cfg_on = load_config(
        "configs/smoke.yaml",
        overrides={
            "model.arch": "flavr",
            "model.context_frames": 2,
            "data.manifest_path": str(synthetic_smoke_manifest),
            "data.patch_size": 64,
            "data.num_workers": 0,
            "loss.perceptual_weight": 0.0,
            "train.epochs": 2,
            "train.batch_size": 2,
            "train.grad_accum_steps": 1,
            "train.max_train_batches": 2,
            "train.max_val_batches": 1,
            "train.warmup_epochs": 0,
            "train.amp_dtype": "fp32",
            "train.output_dir": str(tmp_path / "prog_on"),
        },
    )
    res_on = Trainer(
        cfg_on,
        device=torch.device("cpu"),
        eval_lpips=False,
        show_progress=True,
        progress_console=term_console,
    ).run()
    rendered = buf.getvalue()
    assert res_on.epochs_completed == 2
    assert "Epoch 01/02" in rendered
    assert "Epoch 02/02" in rendered
    assert "val_psnr=" in rendered

    quiet_buf = io.StringIO()
    quiet_console = Console(file=quiet_buf, force_terminal=True, width=140)
    cfg_off = load_config(
        "configs/smoke.yaml",
        overrides={
            "model.arch": "flavr",
            "model.context_frames": 2,
            "data.manifest_path": str(synthetic_smoke_manifest),
            "data.patch_size": 64,
            "data.num_workers": 0,
            "loss.perceptual_weight": 0.0,
            "train.epochs": 1,
            "train.batch_size": 2,
            "train.grad_accum_steps": 1,
            "train.max_train_batches": 2,
            "train.max_val_batches": 1,
            "train.warmup_epochs": 0,
            "train.amp_dtype": "fp32",
            "train.output_dir": str(tmp_path / "prog_off"),
        },
    )
    res_off = Trainer(
        cfg_off,
        device=torch.device("cpu"),
        eval_lpips=False,
        show_progress=False,
        progress_console=quiet_console,
    ).run()
    assert res_off.epochs_completed == 1
    assert quiet_buf.getvalue() == ""


def test_auto_resume_already_complete_and_fresh(
    tmp_path: Path,
    synthetic_smoke_manifest: Path,
) -> None:
    run_dir = tmp_path / "auto_resume_run"
    overrides = {
        "model.arch": "flavr",
        "model.context_frames": 2,
        "data.manifest_path": str(synthetic_smoke_manifest),
        "data.patch_size": 64,
        "data.num_workers": 0,
        "loss.perceptual_weight": 0.0,
        "train.batch_size": 2,
        "train.grad_accum_steps": 1,
        "train.max_train_batches": 2,
        "train.max_val_batches": 1,
        "train.warmup_epochs": 0,
        "train.epochs": 3,
        "train.amp_dtype": "fp32",
        "train.output_dir": str(run_dir),
    }
    cfg = load_config("configs/smoke.yaml", overrides=overrides)

    res1 = Trainer(cfg, device=torch.device("cpu"), eval_lpips=False, show_progress=False).run(
        stop_after_epoch=1
    )
    assert res1.epochs_completed == 1
    assert not res1.interrupted
    assert not res1.already_complete

    # Re-running without resume_from auto-resumes from run_dir/last.pt.
    buf = io.StringIO()
    res2 = Trainer(
        cfg,
        device=torch.device("cpu"),
        eval_lpips=False,
        show_progress=True,
        progress_console=Console(file=buf, force_terminal=False, width=140),
    ).run()
    assert res2.epochs_completed == 3
    assert res2.global_step == 6
    assert res2.resumed_from == (run_dir / "last.pt").resolve()
    assert not res2.already_complete
    assert "Resuming from" in buf.getvalue()

    # Re-running (auto-resume or explicit same-dir resume) when already complete is a no-op.
    tb_events_before = list((run_dir / "tb").glob("events.out.tfevents.*"))
    cfg_before = (run_dir / "config.yaml").read_text(encoding="utf-8")
    res3 = Trainer(cfg, device=torch.device("cpu"), eval_lpips=False, show_progress=False).run()
    assert res3.already_complete
    assert res3.epochs_completed == 3
    assert res3.global_step == 6
    res3_explicit = Trainer(
        cfg, device=torch.device("cpu"), eval_lpips=False, show_progress=False
    ).run(resume_from=run_dir / "last.pt")
    assert res3_explicit.already_complete
    assert list((run_dir / "tb").glob("events.out.tfevents.*")) == tb_events_before
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == cfg_before

    # Passing fresh=True with resume_from fails; fresh=True alone wipes prior artifacts.
    with pytest.raises(ValueError, match="Cannot specify both fresh=True and resume_from"):
        Trainer(cfg, device=torch.device("cpu"), eval_lpips=False).run(
            resume_from=res2.last_checkpoint,
            fresh=True,
        )

    stale_tb = run_dir / "tb" / "stale_marker"
    stale_tb.write_text("old", encoding="utf-8")
    cfg_1ep = load_config("configs/smoke.yaml", overrides={**overrides, "train.epochs": 1})
    res_fresh = Trainer(
        cfg_1ep, device=torch.device("cpu"), eval_lpips=False, show_progress=False
    ).run(fresh=True)
    assert res_fresh.epochs_completed == 1
    assert res_fresh.global_step == 2
    assert res_fresh.resumed_from is None
    assert not res_fresh.already_complete
    assert not stale_tb.exists()

    # Corrupt last.pt raises a clear ValueError mentioning fresh/--fresh.
    corrupt_dir = tmp_path / "corrupt_run"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "last.pt").write_bytes(b"")
    cfg_corrupt = load_config(
        "configs/smoke.yaml", overrides={**overrides, "train.output_dir": str(corrupt_dir)}
    )
    with pytest.raises(ValueError, match="fresh"):
        Trainer(cfg_corrupt, device=torch.device("cpu"), eval_lpips=False).run()


def test_interrupt_mid_epoch_preserves_completed_epoch_and_defers_save(
    tmp_path: Path,
    synthetic_smoke_manifest: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_overrides = {
        "model.arch": "flavr",
        "model.context_frames": 2,
        "data.manifest_path": str(synthetic_smoke_manifest),
        "data.patch_size": 64,
        "data.num_workers": 0,
        "loss.perceptual_weight": 0.0,
        "train.batch_size": 2,
        "train.grad_accum_steps": 1,
        "train.max_train_batches": 2,
        "train.max_val_batches": 1,
        "train.warmup_epochs": 0,
        "train.epochs": 3,
        "train.amp_dtype": "fp32",
    }

    # 1) Interrupt during Epoch 1 before any epoch completes.
    ep1_dir = tmp_path / "int_ep1"
    cfg_ep1 = load_config(
        "configs/smoke.yaml", overrides={**base_overrides, "train.output_dir": str(ep1_dir)}
    )
    t_ep1 = Trainer(cfg_ep1, device=torch.device("cpu"), eval_lpips=False, show_progress=False)

    def _raise_on_ep1(*_args: object, **_kwargs: object) -> dict[str, float]:
        raise KeyboardInterrupt

    monkeypatch.setattr(t_ep1, "_train_epoch", _raise_on_ep1)
    res_ep1 = t_ep1.run()
    assert res_ep1.interrupted
    assert res_ep1.epochs_completed == 0
    assert res_ep1.global_step == 0
    assert res_ep1.target_epochs == 3
    assert not (ep1_dir / "last.pt").exists()
    assert not (ep1_dir / "train_summary.json").exists()

    # 2) Interrupt during Epoch 2 after Epoch 1 saved; global_step & summary stay at Epoch 1.
    ep2_dir = tmp_path / "int_ep2"
    cfg_ep2 = load_config(
        "configs/smoke.yaml", overrides={**base_overrides, "train.output_dir": str(ep2_dir)}
    )
    t_ep2 = Trainer(cfg_ep2, device=torch.device("cpu"), eval_lpips=False, show_progress=False)
    orig_train_epoch = t_ep2._train_epoch

    def _interrupt_on_ep2(epoch: int, *args: object, **kwargs: object) -> dict[str, float]:
        if epoch == 2:
            t_ep2.global_step += 1  # Simulate partial batch progress before interrupt.
            raise KeyboardInterrupt
        return orig_train_epoch(epoch, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(t_ep2, "_train_epoch", _interrupt_on_ep2)
    res_ep2 = t_ep2.run()
    assert res_ep2.interrupted
    assert res_ep2.epochs_completed == 1
    assert res_ep2.global_step == 2
    assert (ep2_dir / "last.pt").is_file()
    summary = json.loads((ep2_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["epochs_completed"] == 1
    assert summary["global_step"] == 2

    # Auto-resume picks up from Epoch 2 and finishes all 3 epochs.
    res_cont = Trainer(
        cfg_ep2, device=torch.device("cpu"), eval_lpips=False, show_progress=False
    ).run()
    assert not res_cont.interrupted
    assert res_cont.epochs_completed == 3
    assert res_cont.global_step == 6
    assert res_cont.resumed_from == (ep2_dir / "last.pt").resolve()
    assert len(res_cont.history) == 3

    # 3) SIGINT arriving inside _save_epoch_checkpoints is deferred until the save finishes.
    def_dir = tmp_path / "int_defer"
    cfg_def = load_config(
        "configs/smoke.yaml", overrides={**base_overrides, "train.output_dir": str(def_dir)}
    )
    t_def = Trainer(cfg_def, device=torch.device("cpu"), eval_lpips=False, show_progress=False)
    orig_save = t_def._save_epoch_checkpoints

    def _sigint_during_save(epoch: int, *args: object, **kwargs: object) -> None:
        if epoch == 1:
            os.kill(os.getpid(), signal.SIGINT)
        orig_save(epoch, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(t_def, "_save_epoch_checkpoints", _sigint_during_save)
    res_def = t_def.run()
    assert res_def.interrupted
    assert res_def.epochs_completed == 1
    assert res_def.global_step == 2
    assert (def_dir / "last.pt").is_file()
    ckpt_def = torch.load(def_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt_def["epoch"] == 1

    # 4) Double SIGINT mid-_atomic_torch_save on Epoch 2 aborts without desyncing history/summary.
    dbl_dir = tmp_path / "int_double"
    cfg_dbl = load_config(
        "configs/smoke.yaml", overrides={**base_overrides, "train.output_dir": str(dbl_dir)}
    )
    t_dbl = Trainer(cfg_dbl, device=torch.device("cpu"), eval_lpips=False, show_progress=False)
    import dfg.engine.trainer as trainer_mod

    orig_atomic_save = trainer_mod._atomic_torch_save
    save_calls = 0

    def _double_sigint_mid_save(payload: dict[str, object], target_path: Path) -> None:
        nonlocal save_calls
        save_calls += 1
        if int(payload["epoch"]) == 2 and target_path.name == "last.pt":
            os.kill(os.getpid(), signal.SIGINT)
            os.kill(os.getpid(), signal.SIGINT)
        orig_atomic_save(payload, target_path)  # type: ignore[arg-type]

    monkeypatch.setattr(trainer_mod, "_atomic_torch_save", _double_sigint_mid_save)
    res_dbl = t_dbl.run()
    assert save_calls >= 2
    assert res_dbl.interrupted
    assert res_dbl.epochs_completed == 1
    assert res_dbl.global_step == 2
    assert len(res_dbl.history) == 1
    ckpt_dbl = torch.load(dbl_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt_dbl["epoch"] == 1
    dbl_summary = json.loads((dbl_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert dbl_summary["epochs_completed"] == 1
    assert dbl_summary["global_step"] == 2

    # 5) SIGTERM during Epoch 2 stops cleanly and preserves Epoch 1.
    term_dir = tmp_path / "int_sigterm"
    cfg_term = load_config(
        "configs/smoke.yaml", overrides={**base_overrides, "train.output_dir": str(term_dir)}
    )
    t_term = Trainer(cfg_term, device=torch.device("cpu"), eval_lpips=False, show_progress=False)
    orig_train_term = t_term._train_epoch

    def _sigterm_on_ep2(epoch: int, *args: object, **kwargs: object) -> dict[str, float]:
        if epoch == 2:
            os.kill(os.getpid(), signal.SIGTERM)
        return orig_train_term(epoch, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(t_term, "_train_epoch", _sigterm_on_ep2)
    res_term = t_term.run()
    assert res_term.interrupted
    assert res_term.epochs_completed == 1
    assert res_term.global_step == 2


def test_init_from_finetune_weights_only_and_guards(
    tmp_path: Path,
    synthetic_smoke_manifest: Path,
) -> None:
    """Verify weights-only fine-tune warm-start starts fresh at Epoch 1 and guards mismatches."""
    base_dir = tmp_path / "base_run"
    base_overrides = {
        "model.arch": "ifnet",
        "model.context_frames": 2,
        "data.manifest_path": str(synthetic_smoke_manifest),
        "data.patch_size": 64,
        "data.num_workers": 0,
        "loss.perceptual_weight": 0.0,
        "train.batch_size": 2,
        "train.grad_accum_steps": 1,
        "train.max_train_batches": 1,
        "train.max_val_batches": 1,
        "train.warmup_epochs": 0,
        "train.epochs": 2,
        "train.amp_dtype": "fp32",
        "train.output_dir": str(base_dir),
    }
    res_base = Trainer(
        load_config("configs/smoke.yaml", overrides=base_overrides),
        device=torch.device("cpu"),
        eval_lpips=False,
        show_progress=False,
    ).run()
    assert res_base.epochs_completed == 2

    ft_dir = tmp_path / "ft_run"
    cfg_ft = load_config(
        "configs/smoke.yaml",
        overrides={**base_overrides, "train.epochs": 1, "train.output_dir": str(ft_dir)},
    )
    res_ft = Trainer(cfg_ft, device=torch.device("cpu"), eval_lpips=False, show_progress=False).run(
        init_from=res_base.last_checkpoint
    )
    assert res_ft.epochs_completed == 1
    assert res_ft.global_step == 1
    assert res_ft.resumed_from is None
    assert "loss/style" in res_ft.history[0]

    # Mutual exclusivity guard with resume_from
    with pytest.raises(ValueError, match="Cannot specify both"):
        Trainer(cfg_ft, device=torch.device("cpu"), eval_lpips=False, show_progress=False).run(
            init_from=res_base.last_checkpoint,
            resume_from=res_base.last_checkpoint,
        )

    # Architecture mismatch guard
    cfg_mismatch = load_config(
        "configs/smoke.yaml",
        overrides={
            **base_overrides,
            "model.arch": "flavr",
            "train.epochs": 1,
            "train.output_dir": str(tmp_path / "ft_bad"),
        },
    )
    with pytest.raises(ValueError, match="Init checkpoint arch"):
        Trainer(
            cfg_mismatch, device=torch.device("cpu"), eval_lpips=False, show_progress=False
        ).run(init_from=res_base.last_checkpoint)
