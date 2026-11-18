"""Stage 0 tests for environment, config validation, customizations, and dfg-lab MCP tools."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from dfg.config import load_config
from dfg.mcp_server import (
    inspect_gpu_status,
    inspect_model_profile,
    list_experiment_runs,
    probe_video_clip,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_gpu_status_reports_valid_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = inspect_gpu_status()
    assert "cuda_available" in gpu
    if torch.cuda.is_available():
        assert gpu["cuda_available"] is True
        assert gpu["total_vram_mb"] > 8000

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu_fallback = inspect_gpu_status()
    assert cpu_fallback == {"cuda_available": False, "device": "cpu"}


@pytest.mark.parametrize(
    "cfg_rel,expected_arch,expected_k",
    [
        ("configs/smoke.yaml", "ifnet", 4),
        ("configs/experiments/flavr_k2.yaml", "flavr", 2),
        ("configs/experiments/flavr_k4.yaml", "flavr", 4),
        ("configs/experiments/ifnet_k2.yaml", "ifnet", 2),
        ("configs/experiments/ifnet_k4.yaml", "ifnet", 4),
        ("configs/experiments/ifnet_k4_multistride.yaml", "ifnet", 4),
        ("configs/experiments/emavfi_k2.yaml", "emavfi", 2),
        ("configs/experiments/emavfi_k4.yaml", "emavfi", 4),
        ("configs/experiments/emavfi_k4_multistride.yaml", "emavfi", 4),
    ],
)
def test_experiment_configs_load(cfg_rel: str, expected_arch: str, expected_k: int) -> None:
    cfg = load_config(REPO_ROOT / cfg_rel)
    assert cfg.model.arch == expected_arch
    assert cfg.model.context_frames == expected_k
    assert cfg.data.patch_size % 64 == 0
    assert cfg.data.temporal_stride % 4 == 0


def test_config_dot_overrides_and_validation(tmp_path: Path) -> None:
    cfg = load_config(
        REPO_ROOT / "configs/base.yaml",
        overrides={"train.lr": 1e-3, "model.arch": "flavr", "loss.perceptual_weight": 0.0},
    )
    assert cfg.train.lr == pytest.approx(1e-3)
    assert cfg.model.arch == "flavr"
    assert cfg.loss.perceptual_weight == 0.0

    with pytest.raises(ValueError, match="Unknown top-level"):
        load_config(REPO_ROOT / "configs/base.yaml", overrides={"training": {"epochs": 1}})

    with pytest.raises(ValueError, match="charbonnier_eps"):
        load_config(REPO_ROOT / "configs/base.yaml", overrides={"loss.charbonnier_eps": 0.0})

    with pytest.raises(ValueError, match="val_every"):
        load_config(REPO_ROOT / "configs/base.yaml", overrides={"train.val_every": 0})

    with pytest.raises(ValueError, match="context_frames"):
        load_config(REPO_ROOT / "configs/base.yaml", overrides={"model.context_frames": 2.0})

    cfg_ms = load_config(
        REPO_ROOT / "configs/base.yaml", overrides={"data.temporal_strides": [4, 8, 12]}
    )
    assert cfg_ms.data.temporal_strides == [4, 8, 12]
    for bad_strides in ([], [4, 6], [True]):
        with pytest.raises(ValueError, match="temporal_strides"):
            load_config(
                REPO_ROOT / "configs/base.yaml", overrides={"data.temporal_strides": bad_strides}
            )

    bad_root = tmp_path / "bad_root.yaml"
    bad_root.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected YAML mapping"):
        load_config(bad_root)

    cyc_a = tmp_path / "a.yaml"
    cyc_b = tmp_path / "b.yaml"
    cyc_a.write_text("_base_: b.yaml\n", encoding="utf-8")
    cyc_b.write_text("_base_: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Circular _base_"):
        load_config(cyc_a)


def test_mcp_tools_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs_dir = tmp_path / "runs"
    results_dir = tmp_path / "results"
    (runs_dir / "exp1").mkdir(parents=True)
    (runs_dir / "exp1" / "last.pt").write_bytes(b"ckpt")
    (runs_dir / "exp1" / "events.out.tfevents.123").write_bytes(b"tb")
    results_dir.mkdir(parents=True)
    (results_dir / "summary.md").write_text("# ok", encoding="utf-8")

    listed = list_experiment_runs(str(runs_dir), str(results_dir))
    assert listed == {
        "runs": [{"name": "exp1", "checkpoints": ["last.pt"], "has_tensorboard": True}],
        "result_files": ["summary.md"],
    }

    not_a_dir = tmp_path / "file_not_dir"
    not_a_dir.write_text("x", encoding="utf-8")
    assert list_experiment_runs(str(not_a_dir), str(not_a_dir)) == {
        "runs": [],
        "result_files": [],
    }

    assert inspect_model_profile(arch="unknown", context_frames=4)["status"] == "error"
    assert inspect_model_profile(arch="ifnet", context_frames=3)["status"] == "error"
    assert inspect_model_profile(arch="ifnet", context_frames=2.0)["status"] == "error"  # type: ignore[arg-type]
    assert inspect_model_profile(arch="ifnet", height=0, width=256)["status"] == "error"

    missing_video = probe_video_clip(str(tmp_path / "missing.mp4"))
    assert missing_video["status"] == "error"

    dummy_video = tmp_path / "clip.mkv"
    dummy_video.write_bytes(b"00")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "streams": [{"codec_type": "video", "width": 640, "height": 360}],
                    "format": {"duration": "N/A"},
                }
            ),
            stderr="",
        ),
    )
    probed = probe_video_clip(str(dummy_video))
    assert probed["status"] == "ok"
    assert probed["duration_sec"] is None


def test_workspace_customizations_and_cli_help() -> None:
    assert (REPO_ROOT / "AGENTS.md").is_file()
    plugin_json = json.loads((REPO_ROOT / ".agents/plugins/dfg-dev/plugin.json").read_text())
    assert plugin_json["name"] == "dfg-dev"
    mcp_cfg = json.loads((REPO_ROOT / ".agents/plugins/dfg-dev/mcp_config.json").read_text())
    assert "dfg-lab" in mcp_cfg["mcpServers"]
    assert (REPO_ROOT / ".agents/plugins/dfg-dev/scripts/run_dfg_mcp.sh").is_file()

    for skill in (
        "vfi-architecture-contracts",
        "rtx4080-training-ops",
        "stage-review-protocol",
        "ffmpeg-video-qa",
    ):
        skill_md = REPO_ROOT / ".agents/skills" / skill / "SKILL.md"
        assert skill_md.is_file(), f"Missing skill {skill_md}"
        content = skill_md.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        frontmatter = yaml.safe_load(content.split("---\n", 2)[1])
        assert frontmatter["name"] == skill
        assert isinstance(frontmatter["description"], str) and frontmatter["description"].strip()
