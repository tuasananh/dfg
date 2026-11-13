"""Stage 0 tests for environment, CUDA availability, config loading, and dfg-lab MCP tools."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dfg.config import load_config
from dfg.mcp_server import inspect_gpu_status, inspect_model_profile, list_experiment_runs

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cuda_available() -> None:
    assert torch.cuda.is_available(), "Expected CUDA GPU (RTX 4080) to be available"
    gpu = inspect_gpu_status()
    assert gpu["cuda_available"] is True
    assert gpu["total_vram_mb"] > 8000


@pytest.mark.parametrize(
    "cfg_rel,expected_arch,expected_k",
    [
        ("configs/smoke.yaml", "ifnet", 4),
        ("configs/experiments/flavr_k2.yaml", "flavr", 2),
        ("configs/experiments/flavr_k4.yaml", "flavr", 4),
        ("configs/experiments/ifnet_k2.yaml", "ifnet", 2),
        ("configs/experiments/ifnet_k4.yaml", "ifnet", 4),
        ("configs/experiments/emavfi_k2.yaml", "emavfi", 2),
        ("configs/experiments/emavfi_k4.yaml", "emavfi", 4),
    ],
)
def test_experiment_configs_load(cfg_rel: str, expected_arch: str, expected_k: int) -> None:
    cfg = load_config(REPO_ROOT / cfg_rel)
    assert cfg.model.arch == expected_arch
    assert cfg.model.context_frames == expected_k
    assert cfg.data.patch_size % 64 == 0
    assert cfg.data.temporal_stride % 4 == 0


def test_mcp_tools_smoke(tmp_path: Path) -> None:
    runs = list_experiment_runs(str(tmp_path / "runs"), str(tmp_path / "results"))
    assert runs == {"runs": [], "result_files": []}

    bad_arch = inspect_model_profile(arch="unknown", context_frames=4)
    assert bad_arch["status"] == "error"

    bad_k = inspect_model_profile(arch="ifnet", context_frames=3)
    assert bad_k["status"] == "error"


def test_workspace_customizations_present() -> None:
    assert (REPO_ROOT / "AGENTS.md").is_file()
    assert (REPO_ROOT / ".agents/plugins/dfg-dev/plugin.json").is_file()
    assert (REPO_ROOT / ".agents/plugins/dfg-dev/mcp_config.json").is_file()
    for skill in (
        "vfi-architecture-contracts",
        "rtx4080-training-ops",
        "stage-review-protocol",
        "ffmpeg-video-qa",
    ):
        skill_md = REPO_ROOT / ".agents/skills" / skill / "SKILL.md"
        assert skill_md.is_file(), f"Missing skill {skill_md}"
