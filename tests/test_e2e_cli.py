"""End-to-end tests for unified CLI (`dfg`), comparison pipeline, and Gradio studio."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dfg import __version__
from dfg.app import (
    DemoSessionManager,
    build_demo,
    create_demo_sample_video,
    run_architecture_race,
    run_single_slowmo,
)
from dfg.cli import app
from dfg.video import probe_video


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
        res_train = runner.invoke(
            app,
            [
                "train",
                str(cfg_path),
                "--epochs",
                "1",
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

    csv_lines = [line for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(csv_lines) == 4
    csv_text = "\n".join(csv_lines)
    for arch in ("flavr", "ifnet", "emavfi"):
        assert arch in csv_text
    assert chart_path.stat().st_size > 1024

    for mp4_path in (grid_path, flow_path, heatmap_path):
        meta = probe_video(mp4_path)
        assert meta.nb_frames == expected_out_frames
        assert pytest.approx(meta.fps, rel=1e-2) == 24.0

    slowmo_out = tmp_path / "slowmo_out.mp4"
    slowmo_flow = tmp_path / "slowmo_flow.mp4"
    res_slowmo = runner.invoke(
        app,
        [
            "slowmo",
            str(sample_mp4),
            str(slowmo_out),
            "--checkpoint",
            str(runs_dir / "ifnet_k4" / "best_psnr.pt"),
            "--tile-size",
            "off",
            "--flow-out",
            str(slowmo_flow),
        ],
    )
    assert res_slowmo.exit_code == 0, res_slowmo.output
    out_meta = probe_video(slowmo_out)
    assert out_meta.nb_frames == expected_out_frames
    assert (out_meta.width, out_meta.height) == (64, 64)
    assert pytest.approx(out_meta.fps, rel=1e-2) == 24.0
    assert probe_video(slowmo_flow).nb_frames == expected_out_frames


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

    grid_vid, race_md, race_rows = run_architecture_race(
        str(sample_mp4),
        context_frames=2,
        tile_mode="off",
        session_manager=manager,
    )
    assert Path(grid_vid).is_file()
    assert probe_video(grid_vid).nb_frames == 17
    assert "3-Architecture Race" in race_md
    assert [row[0] for row in race_rows] == ["FLAVR", "IFNet", "EMA-VFI"]

    # Third run must prune run #1 while preserving the latest runs within max_kept_runs=2.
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
