"""End-to-end tests for unified CLI (`dfg`), comparison pipeline, and Gradio studio."""

from __future__ import annotations

import csv
import json
import math
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from dfg import __version__
from dfg.app import (
    _NO_CHECKPOINT_LABEL,
    DemoSessionManager,
    _extract_ckpt_path,
    build_demo,
    create_demo_sample_video,
    discover_checkpoint_choices,
    discover_default_checkpoints,
    format_eta,
    inspect_checkpoint_for_ui,
    run_architecture_race,
    run_single_slowmo,
)
from dfg.cli import app
from dfg.video import VideoFrameReader, probe_video


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_cli_help_and_version() -> None:
    runner = CliRunner()
    res_ver = runner.invoke(app, ["version"])
    assert res_ver.exit_code == 0, res_ver.output
    assert f"dfg {__version__}" in res_ver.stdout

    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0, res_help.output
    for cmd in (
        "prepare-synthetic",
        "prepare-mp4",
        "prepare-dataset",
        "train",
        "eval",
        "compare",
        "slowmo",
        "demo",
        "mcp",
    ):
        assert cmd in res_help.stdout

    res_train_help = runner.invoke(app, ["train", "--help"])
    assert res_train_help.exit_code == 0, res_train_help.output
    assert "--progress" in res_train_help.stdout
    assert "--no-progress" in res_train_help.stdout


def test_cli_full_pipeline_synthetic_train_eval_compare_and_slowmo(tmp_path: Path) -> None:
    runner = CliRunner()
    data_dir = tmp_path / "data"
    manifest_path = data_dir / "manifest.json"

    res_prep = runner.invoke(
        app,
        [
            "prepare-synthetic",
            "--out-dir",
            str(data_dir),
            "--num-train",
            "2",
            "--num-val",
            "1",
            "--num-test",
            "1",
            "--num-frames",
            "17",
            "--height",
            "64",
            "--width",
            "64",
            "--seed",
            "42",
        ],
    )
    assert res_prep.exit_code == 0, res_prep.output
    assert manifest_path.is_file()

    runs_dir = tmp_path / "runs"
    for arch in ("flavr", "ifnet", "emavfi"):
        cfg_path = Path(f"configs/experiments/{arch}_k4.yaml")
        out_dir = runs_dir / f"{arch}_k4"
        # Exercise `--override train.epochs=1` + scientific float `train.lr=1e-4` on FLAVR,
        # and `--epochs 1` flag on IFNet/EMA-VFI plus `--progress`/`--no-progress`.
        if arch == "flavr":
            extra_args = [
                "--override",
                "train.epochs=1",
                "--override",
                "train.lr=1e-4",
                "--progress",
            ]
        elif arch == "ifnet":
            extra_args = ["--epochs", "1", "--override", "train.lr=2e-4", "--no-progress"]
        else:
            extra_args = ["--epochs", "1", "--override", "train.lr=2e-4"]
        res_train = runner.invoke(
            app,
            [
                "train",
                str(cfg_path),
                *extra_args,
                "--batch-size",
                "2",
                "--patch-size",
                "64",
                "--manifest",
                str(manifest_path),
                "--output-dir",
                str(out_dir),
                "--override",
                "data.num_workers=0",
                "--override",
                "train.grad_accum_steps=1",
                "--override",
                "train.max_train_batches=2",
                "--override",
                "train.max_val_batches=1",
                "--no-lpips",
            ],
        )
        assert res_train.exit_code == 0, f"{arch} train failed:\n{res_train.output}"
        assert (out_dir / "best_psnr.pt").is_file()
        assert (out_dir / "last.pt").is_file()

    eval_json = tmp_path / "eval_ifnet.json"
    res_eval = runner.invoke(
        app,
        [
            "eval",
            str(runs_dir / "ifnet_k4" / "best_psnr.pt"),
            "--manifest",
            str(manifest_path),
            "--split",
            "test",
            "--batch-size",
            "1",
            "--max-batches",
            "1",
            "--lpips-net",
            "alex",
            "--profile-hw",
            "64",
            "64",
            "--out-json",
            str(eval_json),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
    assert eval_payload["arch"] == "ifnet"
    assert eval_payload["context_frames"] == 4
    assert 8.5 <= float(eval_payload["params_m"]) <= 12.0
    assert math.isfinite(float(eval_payload["psnr"]))
    assert -1.0 <= float(eval_payload["ssim"]) <= 1.0
    assert float(eval_payload["lpips"]) >= 0.0
    assert float(eval_payload["temporal_flicker"]) >= 0.0
    assert float(eval_payload["gmacs"]) > 0.0
    assert int(eval_payload["num_frames_evaluated"]) == 3 * int(eval_payload["num_samples"])
    assert float(eval_payload["output_fps_4x"]) == pytest.approx(
        4000.0 / float(eval_payload["latency_ms_per_interval"]), rel=1e-3
    )

    in_frames = 9
    expected_out_frames = (in_frames - 1) * 4 + 1
    sample_mp4 = create_demo_sample_video(
        tmp_path / "sample_9f.mp4",
        num_frames=in_frames,
        height=64,
        width=64,
        fps=24.0,
    )
    gt_mp4 = create_demo_sample_video(
        tmp_path / "gt_33f.mp4",
        num_frames=expected_out_frames,
        height=64,
        width=64,
        fps=24.0,
    )

    compare_dir = tmp_path / "compare_out"
    res_compare = runner.invoke(
        app,
        [
            "compare",
            "--runs-dir",
            str(runs_dir),
            "--manifest",
            str(manifest_path),
            "--split",
            "test",
            "--max-batches",
            "1",
            "--lpips-net",
            "alex",
            "--profile-hw",
            "64",
            "64",
            "--out-dir",
            str(compare_dir),
            "--sample-video",
            str(sample_mp4),
            "--gt-video",
            str(gt_mp4),
            "--tile-size",
            "off",
        ],
    )
    assert res_compare.exit_code == 0, res_compare.output

    csv_path = compare_dir / "benchmark_summary.csv"
    md_path = compare_dir / "benchmark_summary.md"
    chart_path = compare_dir / "quality_vs_latency.png"
    grid_path = compare_dir / "compare_grid.mp4"
    flow_path = compare_dir / "ifnet_flow.mp4"
    heatmap_path = compare_dir / "error_heatmap.mp4"

    for artifact in (csv_path, md_path, chart_path, grid_path, flow_path, heatmap_path):
        assert artifact.is_file(), f"Missing expected compare output: {artifact}"

    with csv_path.open(encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 3
    assert {r["arch"] for r in csv_rows} == {"flavr", "ifnet", "emavfi"}
    md_text = md_path.read_text(encoding="utf-8")
    for r in csv_rows:
        assert f"{float(r['psnr']):.3f}" in md_text
        assert f"{float(r['ssim']):.4f}" in md_text
    assert chart_path.stat().st_size > 1024

    grid_meta = probe_video(grid_path)
    assert grid_meta.nb_frames == expected_out_frames
    assert (grid_meta.width, grid_meta.height) == (3 * 64, 64 + 28)
    assert pytest.approx(grid_meta.fps, rel=1e-2) == 24.0

    heat_meta = probe_video(heatmap_path)
    assert heat_meta.nb_frames == expected_out_frames
    assert (heat_meta.width, heat_meta.height) == (3 * 64, 64 + 28)
    assert probe_video(flow_path).nb_frames == expected_out_frames

    # Compare without IFNet (FLAVR + EMA-VFI only) renders EMA-VFI optical flow cleanly.
    no_ifnet_dir = tmp_path / "compare_no_ifnet"
    res_no_ifnet = runner.invoke(
        app,
        [
            "compare",
            str(runs_dir / "flavr_k4" / "best_psnr.pt"),
            str(runs_dir / "emavfi_k4" / "best_psnr.pt"),
            "--manifest",
            str(manifest_path),
            "--split",
            "test",
            "--max-batches",
            "1",
            "--lpips-net",
            "alex",
            "--profile-hw",
            "64",
            "64",
            "--out-dir",
            str(no_ifnet_dir),
            "--sample-video",
            str(sample_mp4),
            "--tile-size",
            "off",
        ],
    )
    assert res_no_ifnet.exit_code == 0, res_no_ifnet.output
    assert (no_ifnet_dir / "compare_grid.mp4").is_file()
    assert (no_ifnet_dir / "emavfi_flow.mp4").is_file()

    # Tiled slowmo + custom output FPS (48) + flow sync on 128x128 video.
    sample_128 = create_demo_sample_video(
        tmp_path / "sample_128.mp4",
        num_frames=in_frames,
        height=128,
        width=128,
        fps=24.0,
    )
    slowmo_out = tmp_path / "slowmo_out.mp4"
    slowmo_flow = tmp_path / "slowmo_flow.mp4"
    res_slowmo = runner.invoke(
        app,
        [
            "slowmo",
            str(sample_128),
            str(slowmo_out),
            "--checkpoint",
            str(runs_dir / "ifnet_k4" / "best_psnr.pt"),
            "--tile-size",
            "64",
            "--tile-overlap",
            "16",
            "--fps",
            "48",
            "--no-scene-cut",
            "--flow-out",
            str(slowmo_flow),
        ],
    )
    assert res_slowmo.exit_code == 0, res_slowmo.output
    out_meta = probe_video(slowmo_out)
    flow_meta = probe_video(slowmo_flow)
    assert out_meta.nb_frames == expected_out_frames
    assert (out_meta.width, out_meta.height) == (128, 128)
    assert pytest.approx(out_meta.fps, rel=1e-2) == 48.0
    assert flow_meta.nb_frames == expected_out_frames
    assert (flow_meta.width, flow_meta.height) == (128, 128)
    assert pytest.approx(flow_meta.fps, rel=1e-2) == 48.0

    # Verify anchor frames at positions 0, 4, 8... stay close to input anchors.
    with (
        VideoFrameReader(sample_128, as_float=False) as in_r,
        VideoFrameReader(slowmo_out, as_float=False) as out_r,
    ):
        in_list = list(in_r)
        out_list = list(out_r)
    for k_idx, orig_frame in enumerate(in_list):
        mae = float(
            np.abs(out_list[k_idx * 4].astype(np.float32) - orig_frame.astype(np.float32)).mean()
        )
        assert mae < 4.5, f"Anchor frame mismatch at interval boundary {k_idx}: MAE={mae}"

    # Checkpoint metadata should override folder substring when discovering race defaults.
    misleading_dir = tmp_path / "flavr_runs" / "ifnet_k4"
    misleading_dir.mkdir(parents=True)
    shutil.copy2(runs_dir / "ifnet_k4" / "best_psnr.pt", misleading_dir / "best_psnr.pt")
    f_ckpt, i_ckpt, e_ckpt = discover_default_checkpoints(tmp_path / "flavr_runs", context_frames=4)
    assert f_ckpt == "" and e_ckpt == ""
    assert Path(i_ckpt) == misleading_dir / "best_psnr.pt"

    # Cross-arch checkpoint override in single-mode names file with resolved arch & works in race mode.
    ws_test = DemoSessionManager(workspace_dir=tmp_path / "ckpt_race_ws", max_kept_runs=3)
    override_vid, _, override_md, _ = run_single_slowmo(
        str(sample_mp4),
        arch="flavr",
        context_frames=2,
        checkpoint_path=runs_dir / "ifnet_k4" / "best_psnr.pt",
        tile_mode="off",
        render_flow=False,
        session_manager=ws_test,
    )
    assert Path(override_vid).name == "slowmo_ifnet_k4.mp4"
    assert "overrides selection" in override_md.lower()

    race_dup_grid, _, race_dup_rows = run_architecture_race(
        str(sample_mp4),
        context_frames=4,
        checkpoint_map={
            "flavr": runs_dir / "ifnet_k4" / "best_psnr.pt",
            "ifnet": runs_dir / "ifnet_k4" / "best_psnr.pt",
            "emavfi": None,
        },
        tile_mode="off",
        session_manager=ws_test,
    )
    assert [r[0] for r in race_dup_rows] == ["IFNet", "IFNet #2", "EMA-VFI"]
    assert (probe_video(race_dup_grid).width, probe_video(race_dup_grid).height) == (
        3 * 64,
        64 + 28,
    )
    ws_test.close()


def test_cli_error_handling(tmp_path: Path) -> None:
    runner = CliRunner()
    sample_mp4 = create_demo_sample_video(
        tmp_path / "sample.mp4", num_frames=5, height=64, width=64, fps=24.0
    )

    assert runner.invoke(app, ["eval", str(tmp_path / "missing.pt")]).exit_code != 0
    assert (
        runner.invoke(
            app,
            [
                "train",
                "configs/smoke.yaml",
                "--override",
                "invalid_override_without_equals",
            ],
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(
            app, ["slowmo", str(tmp_path / "missing.mp4"), str(tmp_path / "out.mp4")]
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(
            app,
            [
                "slowmo",
                str(sample_mp4),
                str(tmp_path / "out.mp4"),
                "--arch",
                "flavr",
                "--flow-out",
                str(tmp_path / "flow.mp4"),
            ],
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(
            app,
            [
                "train",
                "configs/experiments/ifnet_k4.yaml",
                "--epochs",
                "1",
                "--override",
                'train={"warmup_epochs": 5}',
            ],
        ).exit_code
        != 0
    )
    assert runner.invoke(app, ["eval", "configs/smoke.yaml", "--split", "bogus"]).exit_code != 0
    assert runner.invoke(app, ["compare", "--gt-video", str(sample_mp4)]).exit_code != 0
    assert (
        runner.invoke(app, ["compare", "configs/smoke.yaml", "--runs-dir", str(tmp_path)]).exit_code
        != 0
    )
    assert (
        runner.invoke(app, ["compare", "--runs-dir", str(tmp_path / "empty_runs")]).exit_code != 0
    )


def test_gradio_app_callbacks_session_cleanup_and_http(tmp_path: Path) -> None:
    ws_dir = tmp_path / "gradio_ws"
    demo = build_demo(workspace_dir=ws_dir)
    assert len(demo.blocks) > 0

    manager = DemoSessionManager(workspace_dir=ws_dir / "sessions", max_kept_runs=2)
    sample_mp4 = create_demo_sample_video(
        tmp_path / "gradio_sample.mp4",
        num_frames=5,
        height=64,
        width=64,
        fps=24.0,
    )

    with pytest.raises(ValueError):
        run_single_slowmo(None, session_manager=manager)

    out_vid, flow_vid, notes_md, single_rows = run_single_slowmo(
        str(sample_mp4),
        arch="ifnet",
        context_frames=2,
        tile_mode="off",
        render_flow=True,
        session_manager=manager,
    )
    assert Path(out_vid).is_file()
    assert flow_vid is not None and Path(flow_vid).is_file()
    assert "untrained" in notes_md.lower()
    assert any(row[0] == "Frames (In -> Out)" and row[1] == "5 -> 17" for row in single_rows)
    assert probe_video(out_vid).nb_frames == 17
    assert probe_video(flow_vid).nb_frames == 17

    # Progress + ETA callback reporting for Single Model (with flow) and 3-Architecture Race.
    single_events: list[tuple[float, str]] = []

    def _rec_single(frac: float, desc: str | None = None) -> None:
        single_events.append((float(frac), str(desc or "")))

    run_single_slowmo(
        str(sample_mp4),
        arch="ifnet",
        context_frames=2,
        tile_mode="off",
        render_flow=True,
        session_manager=manager,
        progress=_rec_single,
    )
    assert single_events[0][0] == 0.0
    assert single_events[-1][0] == 1.0
    assert [e[0] for e in single_events] == sorted(e[0] for e in single_events)
    assert any("intervals" in desc and "ETA:" in desc for _, desc in single_events)
    assert any("HSV Flow" in desc for _, desc in single_events)

    race_events: list[tuple[float, str]] = []

    def _rec_race(frac: float, desc: str | None = None) -> None:
        race_events.append((float(frac), str(desc or "")))

    # Flow-free FLAVR with render_flow=True must succeed gracefully and skip flow rather than crashing;
    # EMA-VFI now exposes flow tensors and renders flow MP4 when requested.
    flavr_vid, flavr_flow, flavr_md, _ = run_single_slowmo(
        str(sample_mp4),
        arch="flavr",
        context_frames=2,
        tile_mode="off",
        render_flow=True,
        session_manager=manager,
        session_key="user_b",
    )
    assert Path(flavr_vid).is_file()
    assert flavr_flow is None
    assert "does not expose explicit optical flow tensors" in flavr_md

    emavfi_vid, emavfi_flow, _, _ = run_single_slowmo(
        str(sample_mp4),
        arch="emavfi",
        context_frames=2,
        tile_mode="off",
        render_flow=True,
        session_manager=manager,
        session_key="user_c",
    )
    assert Path(emavfi_vid).is_file()
    assert emavfi_flow is not None and Path(emavfi_flow).is_file()

    grid_vid, race_md, race_rows = run_architecture_race(
        str(sample_mp4),
        context_frames=2,
        tile_mode="off",
        session_manager=manager,
        progress=_rec_race,
    )
    assert race_events[0][0] == 0.0
    assert race_events[-1][0] == 1.0
    assert [e[0] for e in race_events] == sorted(e[0] for e in race_events)
    assert any("[1/3]" in desc and "Total ETA:" in desc for _, desc in race_events)
    assert any("Comparison Grid" in desc and "frames" in desc for _, desc in race_events)
    assert Path(grid_vid).is_file()
    assert probe_video(grid_vid).nb_frames == 17
    assert "3-Architecture Race" in race_md
    assert [row[0] for row in race_rows] == ["FLAVR", "IFNet", "EMA-VFI"]

    # Third default-session run prunes run #1 while preserving other session ("user_b") & latest runs.
    extra_vid, _, _, _ = run_single_slowmo(
        str(sample_mp4),
        arch="flavr",
        context_frames=2,
        tile_mode="off",
        render_flow=False,
        session_manager=manager,
    )
    assert not Path(out_vid).exists()
    assert Path(grid_vid).is_file()
    assert Path(extra_vid).is_file()
    assert Path(emavfi_vid).is_file()
    manager.close()
    demo.dfg_session_manager.close()  # type: ignore[attr-defined]

    # Verify live Gradio HTTP readiness via CLI `dfg demo` on an ephemeral port.
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from dfg.cli import app; app()",
            "demo",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workspace-dir",
            str(tmp_path / "srv_ws"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 20.0
        body = ""
        status = 0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stdout, stderr = proc.communicate(timeout=2)
                pytest.fail(f"dfg demo exited early ({proc.returncode}):\n{stdout}\n{stderr}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2.0) as resp:
                    status = int(resp.status)
                    body = resp.read().decode("utf-8", errors="replace")
                    if status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        assert status == 200
        assert "gradio" in body.lower() or "deep frame generation" in body.lower()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_gradio_checkpoint_discovery_and_auto_infer(tmp_path: Path) -> None:
    import torch

    from dfg.config import ExperimentConfig

    assert format_eta(None) == "estimating..."
    assert format_eta(12.2) == "12s"
    assert format_eta(125.0) == "2m 05s"
    assert format_eta(3665.0) == "1h 01m"

    runs_dir = tmp_path / "runs"
    flavr_dir = runs_dir / "flavr_k2"
    ifnet_dir = runs_dir / "ifnet_k4"
    flavr_dir.mkdir(parents=True)
    ifnet_dir.mkdir(parents=True)

    cfg_flavr = ExperimentConfig()
    cfg_flavr.model.arch = "flavr"
    cfg_flavr.model.context_frames = 2
    flavr_best = flavr_dir / "best_psnr.pt"
    flavr_last = flavr_dir / "last.pt"
    torch.save({"config": cfg_flavr.to_dict(), "model_state": {}}, flavr_best)
    torch.save({"config": cfg_flavr.to_dict(), "model_state": {}}, flavr_last)

    cfg_ifnet = ExperimentConfig()
    cfg_ifnet.model.arch = "ifnet"
    cfg_ifnet.model.context_frames = 4
    ifnet_best = ifnet_dir / "best_psnr.pt"
    torch.save({"config": cfg_ifnet.to_dict(), "model_state": {}}, ifnet_best)

    bad_ckpt = runs_dir / "bad.pt"
    torch.save({"unexpected": 1}, bad_ckpt)

    choices = discover_checkpoint_choices(runs_dir)
    assert choices[0] == _NO_CHECKPOINT_LABEL
    assert str(flavr_best) in choices
    assert str(flavr_last) in choices
    assert choices.index(str(flavr_best)) < choices.index(str(flavr_last))
    assert str(ifnet_best) in choices

    assert _extract_ckpt_path(_NO_CHECKPOINT_LABEL, None) == ""
    assert _extract_ckpt_path(str(ifnet_best), None) == str(ifnet_best)
    assert _extract_ckpt_path(str(ifnet_best), str(flavr_best)) == str(flavr_best)
    assert _extract_ckpt_path(str(ifnet_best), {"path": str(flavr_best)}) == str(flavr_best)

    arch_none, k_none, inter_none, md_none = inspect_checkpoint_for_ui(_NO_CHECKPOINT_LABEL)
    assert (arch_none, k_none, inter_none) == ("ifnet", 4, True)
    assert "no checkpoint selected" in md_none.lower()

    arch_f, k_f, inter_f, md_f = inspect_checkpoint_for_ui(flavr_best)
    assert (arch_f, k_f, inter_f) == ("flavr", 2, False)
    assert "FLAVR" in md_f and "K=2" in md_f

    arch_bad, k_bad, inter_bad, md_bad = inspect_checkpoint_for_ui(bad_ckpt)
    assert (arch_bad, k_bad, inter_bad) == ("ifnet", 4, True)
    assert "warning" in md_bad.lower()

    demo = build_demo(
        default_checkpoint=flavr_best,
        workspace_dir=tmp_path / "demo_ws",
        runs_dir=runs_dir,
    )
    assert len(demo.blocks) > 0
    demo.dfg_session_manager.close()  # type: ignore[attr-defined]


def test_cli_train_auto_resume_fresh_already_complete_and_sigint(tmp_path: Path) -> None:
    runner = CliRunner()
    data_dir = tmp_path / "data"
    manifest_path = data_dir / "manifest.json"
    res_prep = runner.invoke(
        app,
        [
            "prepare-synthetic",
            "--out-dir",
            str(data_dir),
            "--num-train",
            "4",
            "--num-val",
            "1",
            "--num-test",
            "0",
            "--num-frames",
            "17",
            "--height",
            "64",
            "--width",
            "64",
            "--seed",
            "7",
        ],
    )
    assert res_prep.exit_code == 0, res_prep.output

    out_dir = tmp_path / "runs" / "ifnet_resume"
    common_args = [
        "train",
        "configs/experiments/ifnet_k2.yaml",
        "--batch-size",
        "2",
        "--patch-size",
        "64",
        "--manifest",
        str(manifest_path),
        "--output-dir",
        str(out_dir),
        "--override",
        "data.num_workers=0",
        "--override",
        "train.grad_accum_steps=1",
        "--override",
        "train.warmup_epochs=0",
        "--override",
        "train.max_train_batches=2",
        "--override",
        "train.max_val_batches=1",
        "--no-lpips",
        "--no-progress",
    ]

    # Conflicting --fresh + --resume is rejected.
    bad_res = runner.invoke(app, [*common_args, "--fresh", "--resume", str(manifest_path)])
    assert bad_res.exit_code != 0
    assert "Cannot use --fresh and --resume together" in bad_res.output

    # Train 1 epoch.
    res1 = runner.invoke(app, [*common_args, "--epochs", "1"])
    assert res1.exit_code == 0, res1.output
    assert (out_dir / "last.pt").is_file()

    # Re-running at the same epoch count is a clean no-op with guidance.
    res_done = runner.invoke(app, [*common_args, "--epochs", "1"])
    assert res_done.exit_code == 0, res_done.output
    assert "already complete" in res_done.output.lower()
    assert "--fresh" in res_done.output

    # Increasing --epochs auto-resumes from Epoch 2 without needing --resume.
    res2 = runner.invoke(app, [*common_args, "--epochs", "2"])
    assert res2.exit_code == 0, res2.output
    assert "Resumed From" in res2.output
    summary2 = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary2["epochs_completed"] == 2

    # --fresh discards the 2-epoch run and restarts cleanly from Epoch 1.
    res_fresh = runner.invoke(app, [*common_args, "--epochs", "1", "--fresh"])
    assert res_fresh.exit_code == 0, res_fresh.output
    summary_fresh = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary_fresh["epochs_completed"] == 1

    # Helper to run CLI training in a real subprocess and deliver SIGINT at a target epoch.
    def _run_sigint_subprocess(
        target_dir: Path,
        stop_at_epoch: int,
        extra_cli_args: list[str] | None = None,
    ) -> tuple[int, str, str]:
        harness = (
            "import sys, time\n"
            "from dfg.cli import app\n"
            "from dfg.engine.trainer import Trainer\n"
            "orig = Trainer._train_epoch\n"
            f"STOP_EP = {stop_at_epoch}\n"
            "def wrapped(self, epoch, *a, **kw):\n"
            "    if epoch == STOP_EP:\n"
            "        print('READY_FOR_SIGINT', flush=True)\n"
            "        while True:\n"
            "            time.sleep(0.05)\n"
            "    return orig(self, epoch, *a, **kw)\n"
            "Trainer._train_epoch = wrapped\n"
            "sys.argv = sys.argv[1:]\n"
            "app()\n"
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                harness,
                "dfg",
                "train",
                "configs/experiments/flavr_k2.yaml",
                "--epochs",
                "3",
                "--batch-size",
                "2",
                "--patch-size",
                "64",
                "--manifest",
                str(manifest_path),
                "--output-dir",
                str(target_dir),
                "--override",
                "data.num_workers=2",
                "--override",
                "train.grad_accum_steps=1",
                "--override",
                "train.warmup_epochs=0",
                "--override",
                "train.max_train_batches=2",
                "--override",
                "train.max_val_batches=1",
                "--no-lpips",
                "--no-progress",
                *(extra_cli_args or []),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            sel = selectors.DefaultSelector()
            sel.register(proc.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + 30.0
            seen_ready = False
            collected_out: list[str] = []
            try:
                while time.monotonic() < deadline:
                    remaining = max(0.05, min(0.5, deadline - time.monotonic()))
                    events = sel.select(timeout=remaining)
                    if not events:
                        if proc.poll() is not None:
                            break
                        continue
                    line = proc.stdout.readline()
                    if not line:
                        break
                    collected_out.append(line)
                    if "READY_FOR_SIGINT" in line:
                        seen_ready = True
                        break
            finally:
                sel.close()
            assert seen_ready, (
                f"Subprocess never reached Epoch {stop_at_epoch}:\n{''.join(collected_out)}"
            )
            proc.send_signal(signal.SIGINT)
            rest_out, stderr = proc.communicate(timeout=20)
            return int(proc.returncode), "".join(collected_out) + rest_out, stderr
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    # 1) SIGINT during Epoch 1 (before any epoch completes) exits 130 cleanly with no checkpoint.
    ep1_sig_dir = tmp_path / "runs" / "sigint_ep1"
    rc_ep1, out_ep1, err_ep1 = _run_sigint_subprocess(ep1_sig_dir, stop_at_epoch=1)
    assert rc_ep1 == 130, f"Unexpected rc={rc_ep1}\n{out_ep1}\n{err_ep1}"
    assert "Traceback" not in err_ep1
    assert "Training stopped during Epoch 1/3" in out_ep1
    assert not (ep1_sig_dir / "last.pt").exists()
    assert not (ep1_sig_dir / "train_summary.json").exists()

    # 2) SIGINT during Epoch 2 with --fresh warns not to re-run --fresh, and saves Epoch 1.
    sig_dir = tmp_path / "runs" / "sigint_run"
    rc_ep2, out_ep2, err_ep2 = _run_sigint_subprocess(
        sig_dir, stop_at_epoch=2, extra_cli_args=["--fresh"]
    )
    assert rc_ep2 == 130, f"Unexpected rc={rc_ep2}\n{out_ep2}\n{err_ep2}"
    assert "Traceback" not in err_ep2
    assert "Training paused after Epoch 1/3" in out_ep2
    assert "Re-run without --fresh to continue from Epoch 2" in out_ep2
    assert (sig_dir / "last.pt").is_file()
    sig_summary = json.loads((sig_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert sig_summary["epochs_completed"] == 1

    # Re-running without --fresh auto-resumes from Epoch 2 and finishes at Epoch 3.
    res_cont = runner.invoke(
        app,
        [
            "train",
            "configs/experiments/flavr_k2.yaml",
            "--epochs",
            "3",
            "--batch-size",
            "2",
            "--patch-size",
            "64",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(sig_dir),
            "--override",
            "data.num_workers=0",
            "--override",
            "train.grad_accum_steps=1",
            "--override",
            "train.warmup_epochs=0",
            "--override",
            "train.max_train_batches=2",
            "--override",
            "train.max_val_batches=1",
            "--no-lpips",
        ],
    )
    assert res_cont.exit_code == 0, res_cont.output
    assert "Resuming from" in res_cont.output
    assert "Resumed From" in res_cont.output
    cont_summary = json.loads((sig_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert cont_summary["epochs_completed"] == 3
