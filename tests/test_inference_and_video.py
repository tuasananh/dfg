"""Stage 4 tests: ffmpeg streaming I/O, Hann overlap tiling, scene cuts, metrics, and visualizers."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from dfg.config import load_config
from dfg.data.prepare import generate_synthetic_dataset
from dfg.engine import (
    Trainer,
    VideoSlowMoInferencer,
    build_tile_weight_2d,
    compute_scene_cut_score,
    compute_tile_grid,
)
from dfg.eval import (
    compute_lpips,
    compute_psnr,
    compute_ssim,
    compute_temporal_flicker_error,
    evaluate_checkpoint,
    profile_model,
    render_comparison_grid_video,
    render_error_heatmap,
    render_error_heatmap_video,
    render_flow_video,
    write_benchmark_reports,
)
from dfg.eval.visualize import flow_to_rgb
from dfg.mcp_server import probe_video_clip
from dfg.models import build_model
from dfg.models.base import BaseFrameGenerator, ModelOutput
from dfg.video import VideoFrameReader, VideoFrameWriter, probe_video


class _ConstantFillModel(BaseFrameGenerator):
    """Deterministic toy model outputting an exact input blend or constant value for seam checks."""

    def __init__(self, context_frames: int = 4) -> None:
        super().__init__(context_frames=context_frames, base_channels=None)
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def _forward_at_t(
        self,
        padded_anchors: torch.Tensor,
        t: torch.Tensor,
        cached_context: object = None,
    ) -> ModelOutput:
        _ = cached_context
        idx0 = 0 if self.context_frames == 2 else 1
        i0 = padded_anchors[:, idx0]
        i1 = padded_anchors[:, idx0 + 1]
        alpha = t.view(-1, 1, 1, 1).to(dtype=i0.dtype, device=i0.device)
        out = ((1.0 - alpha) * i0 + alpha * i1).unsqueeze(1)
        return ModelOutput(frames=out)


def _make_animated_frames(n: int = 16, h: int = 128, w: int = 128) -> list[np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames: list[np.ndarray] = []
    for t in range(n):
        cx = 24.0 + 4.0 * t
        cy = 64.0 + 16.0 * math.sin(0.4 * t)
        dist = np.hypot(xx - cx, yy - cy)
        bg = np.stack(
            [
                np.clip(0.2 + 0.4 * (xx / max(1, w - 1)), 0.0, 1.0),
                np.clip(0.15 + 0.5 * (yy / max(1, h - 1)), 0.0, 1.0),
                np.full_like(xx, 0.35),
            ],
            axis=-1,
        )
        mask = (dist < 18.0)[..., None]
        fg = np.array([0.92, 0.28, 0.16], dtype=np.float32).reshape(1, 1, 3)
        img = np.where(mask, fg, bg)
        frames.append(np.rint(img * 255.0).astype(np.uint8))
    return frames


def _write_test_mp4(path: Path, frames: list[np.ndarray], fps: float = 24.0) -> None:
    h, w = frames[0].shape[:2]
    with VideoFrameWriter(path, width=w, height=h, fps=fps, crf=18) as writer:
        for fr in frames:
            writer.write_frame(fr)


def test_ffmpeg_roundtrip_probe_early_break_and_slow_audio(tmp_path: Path) -> None:
    frames = _make_animated_frames(n=16, h=128, w=128)
    vid_path = tmp_path / "clip.mp4"
    _write_test_mp4(vid_path, frames, fps=24.0)

    meta = probe_video(vid_path)
    assert meta.width == 128
    assert meta.height == 128
    assert meta.fps == pytest.approx(24.0)
    assert meta.nb_frames == 16
    assert meta.pix_fmt == "yuv420p"
    assert meta.has_audio is False

    # Verify early break cleanly terminates ffmpeg decode without SIGPIPE errors.
    with VideoFrameReader(vid_path, as_float=False) as reader:
        first_frame = next(iter(reader))
        assert first_frame.shape == (128, 128, 3)
        assert first_frame.dtype == np.uint8

    # Full read recovers exact 16 frames.
    with VideoFrameReader(vid_path, as_float=True) as reader:
        read_back = list(reader)
        assert reader.frames_read == 16
    assert len(read_back) == 16
    assert read_back[0].dtype == np.float32
    assert 0.0 <= float(read_back[0].min()) <= float(read_back[0].max()) <= 1.0

    # Audio muxing + 0.25x slow-mo atempo=0.5,atempo=0.5 verification.
    av_path = tmp_path / "clip_with_audio.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(vid_path),
            "-f",
            "lavfi",
            "-t",
            "0.7",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-shortest",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            str(av_path),
        ],
        check=True,
    )
    av_meta = probe_video(av_path)
    assert av_meta.has_audio is True

    slow_av_path = tmp_path / "slow_av.mp4"
    with VideoFrameWriter(
        slow_av_path,
        width=128,
        height=128,
        fps=24.0,
        audio_source=av_path,
        audio_tempo=0.25,
    ) as writer:
        for fr in frames:
            for _ in range(4):
                writer.write_frame(fr)
    slow_meta = probe_video(slow_av_path)
    assert slow_meta.has_audio is True
    assert slow_meta.nb_frames == 64
    assert slow_meta.duration_sec is not None and slow_meta.duration_sec > 2.2

    with pytest.raises(FileNotFoundError):
        probe_video(tmp_path / "nonexistent.mp4")


def test_tile_weights_partition_of_unity_and_seamfree_blending() -> None:
    dev = torch.device("cpu")
    for (h, w), tile, ov in (
        ((192, 192), 128, 64),
        ((200, 215), 128, 64),
        ((300, 320), 192, 48),
    ):
        tiles = compute_tile_grid(h, w, tile_size=tile, overlap=ov)
        assert len(tiles) >= 4
        weight_sum = torch.zeros(1, 1, h, w, dtype=torch.float32, device=dev)
        for y0, y1, x0, x1 in tiles:
            w2d = build_tile_weight_2d(y0, y1, x0, x1, h, w, ov, device=dev)
            assert float(w2d.min().item()) > 0.0
            weight_sum[:, :, y0:y1, x0:x1] += w2d
        norm_weights = torch.zeros(1, 1, h, w, dtype=torch.float32, device=dev)
        for y0, y1, x0, x1 in tiles:
            w2d = build_tile_weight_2d(y0, y1, x0, x1, h, w, ov, device=dev)
            norm_weights[:, :, y0:y1, x0:x1] += w2d / weight_sum[:, :, y0:y1, x0:x1]
        assert torch.allclose(norm_weights, torch.ones_like(norm_weights), atol=1e-6)

    # Constant / gradient input through linear-blend model must match tiled vs untiled identically.
    model = _ConstantFillModel(context_frames=4)
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, 197),
        torch.linspace(0.0, 1.0, 213),
        indexing="ij",
    )
    base = torch.stack([xx, yy, 0.5 * (xx + yy)], dim=0)
    anchors = torch.stack([base * 0.2, base * 0.3, base * 0.9, base * 1.0], dim=0)

    untiled = VideoSlowMoInferencer(
        model, device="cpu", tile_size=None, scene_threshold=None
    ).interpolate_interval(anchors)[0]
    tiled = VideoSlowMoInferencer(
        model, device="cpu", tile_size=128, tile_overlap=64, scene_threshold=None
    ).interpolate_interval(anchors)[0]
    assert tiled.shape == (3, 3, 197, 213)
    assert torch.allclose(tiled, untiled, atol=1e-5)

    with pytest.raises(ValueError, match="tile_overlap"):
        VideoSlowMoInferencer(model, device="cpu", tile_size=64)

    assert compute_scene_cut_score(torch.zeros(3, 16, 16), torch.ones(3, 16, 16)) == pytest.approx(
        1.0, abs=1e-6
    )


@pytest.mark.parametrize("context_frames", [2, 4])
def test_4n_minus_3_counts_and_scene_cut_suppression(context_frames: int) -> None:
    model = _ConstantFillModel(context_frames=context_frames)
    infer = VideoSlowMoInferencer(model, device="cpu", tile_size=None, scene_threshold=0.35)

    dark_seq = [np.full((64, 64, 3), fill_value=20 + 4 * i, dtype=np.uint8) for i in range(3)]
    bright_seq = [np.full((64, 64, 3), fill_value=240 - 4 * i, dtype=np.uint8) for i in range(3)]
    stream = dark_seq + bright_seq  # Abrupt dark -> white scene cut between index 2 and 3.

    stats: dict[str, int] = {}
    out = list(infer.iter_interpolated_frames(stream, stats=stats))
    assert stats["input_frames"] == 6
    assert stats["output_frames"] == len(out) == 4 * 6 - 3
    assert stats["scene_cuts"] == 1

    # At cut interval [idx 2 -> idx 3], output slots 8+1, 8+2, 8+3 must freeze on idx 2 (no grey ghosting).
    anchor_2 = out[8]
    for slot in (9, 10, 11):
        assert np.array_equal(out[slot], anchor_2)

    # Boundary counts: N=1 -> 1 frame, N=2 -> 5 frames, N=3 -> 9 frames.
    assert len(list(infer.iter_interpolated_frames(dark_seq[:1]))) == 1
    assert len(list(infer.iter_interpolated_frames(dark_seq[:2]))) == 5
    assert len(list(infer.iter_interpolated_frames(dark_seq[:3]))) == 9


def test_end_to_end_tiled_4x_slowmo_video_and_ffprobe(tmp_path: Path) -> None:
    frames = _make_animated_frames(n=16, h=128, w=128)
    in_mp4 = tmp_path / "input_16.mp4"
    out_mp4 = tmp_path / "slowmo_4x.mp4"
    _write_test_mp4(in_mp4, frames, fps=30.0)

    model = build_model("ifnet", context_frames=4)
    infer = VideoSlowMoInferencer(
        model,
        tile_size=96,
        tile_overlap=32,
        scene_threshold=0.35,
    )
    result = infer.interpolate_video(in_mp4, out_mp4)
    assert result.input_frames == 16
    assert result.output_frames == 4 * 16 - 3 == 61
    assert result.tiles_per_interval == 4

    meta = probe_video(out_mp4)
    assert meta.nb_frames == 61
    assert meta.fps == pytest.approx(30.0)
    assert meta.pix_fmt == "yuv420p"
    assert meta.width == 128
    assert meta.height == 128

    mcp_probe = probe_video_clip(str(out_mp4))
    assert mcp_probe["status"] == "ok"
    assert int(mcp_probe["video"]["nb_frames"]) == 61


def test_metrics_profiler_and_checkpoint_evaluation(tmp_path: Path) -> None:
    torch.manual_seed(7)
    x = torch.rand(2, 3, 64, 64)
    y = torch.clamp(x + 0.1 * torch.randn_like(x), 0.0, 1.0)

    assert compute_psnr(x, x) == pytest.approx(100.0, abs=1e-5)
    assert compute_psnr(torch.zeros(1, 3, 32, 32), torch.ones(1, 3, 32, 32)) == pytest.approx(0.0)
    assert compute_psnr(x, y) > 10.0

    assert compute_ssim(x, x) == pytest.approx(1.0, abs=1e-6)
    assert compute_ssim(x, y) < 0.99
    assert compute_ssim(x, 1.0 - x) < 0.25
    if torch.cuda.is_available():
        const_a = torch.full((1, 3, 64, 64), 0.9, device="cuda")
        const_b = torch.full((1, 3, 64, 64), 0.8, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ssim_amp = compute_ssim(const_a, const_b)
        assert 0.9 < ssim_amp <= 1.0

    lp_same = compute_lpips(x, x, net="alex")
    lp_diff = compute_lpips(x, y, net="alex")
    assert lp_same == pytest.approx(0.0, abs=1e-5)
    assert lp_diff > lp_same

    seq = torch.rand(2, 5, 3, 32, 32)
    assert compute_temporal_flicker_error(seq, seq) == pytest.approx(0.0, abs=1e-7)
    jitter = torch.zeros_like(seq)
    jitter[:, ::2] = 0.25
    assert compute_temporal_flicker_error((seq + jitter).clamp(0.0, 1.0), seq) > 0.05

    model = build_model("flavr", context_frames=2)
    prof = profile_model(model, hw=(128, 128), warmup=1, iters=3)
    assert prof.arch == "flavr"
    assert 8.5 <= prof.params_m <= 12.0
    assert prof.macs > 0
    assert prof.output_fps_4x > 0.0
    if torch.cuda.is_available():
        assert prof.peak_vram_mb > 0.0

    # Mini 1-epoch train -> evaluate_checkpoint on synthetic test split.
    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "synth",
        num_train=2,
        num_val=1,
        num_test=1,
        num_frames=17,
        height=128,
        width=128,
        seed=5,
    )
    run_dir = tmp_path / "run_eval"
    cfg = load_config(
        "configs/smoke.yaml",
        overrides={
            "model.arch": "ifnet",
            "model.context_frames": 2,
            "data.manifest_path": str(manifest),
            "data.patch_size": 128,
            "data.num_workers": 0,
            "loss.perceptual_weight": 0.0,
            "train.epochs": 1,
            "train.max_train_batches": 1,
            "train.max_val_batches": 1,
            "train.output_dir": str(run_dir),
        },
    )
    res = Trainer(cfg, eval_lpips=False).run()
    metrics = evaluate_checkpoint(
        res.last_checkpoint,
        split="test",
        max_batches=1,
        lpips_net="alex",
        profile_hw=(128, 128),
    )
    assert metrics.arch == "ifnet"
    assert metrics.context_frames == 2
    assert 8.5 <= metrics.params_m <= 12.0
    assert metrics.psnr > 0.0
    assert 0.0 <= metrics.ssim <= 1.0
    assert metrics.lpips >= 0.0
    assert metrics.temporal_flicker >= 0.0
    assert metrics.output_fps_4x > 0.0


def test_visualizers_flow_heatmap_grid_and_reports(tmp_path: Path) -> None:
    # Cardinal flow vectors produce distinct HSV wheel colors; zero flow -> black.
    cardinals = []
    for dx, dy in ((5.0, 0.0), (0.0, 5.0), (-5.0, 0.0), (0.0, -5.0)):
        flow = np.zeros((16, 16, 2), dtype=np.float32)
        flow[..., 0] = dx
        flow[..., 1] = dy
        cardinals.append(tuple(int(v) for v in flow_to_rgb(flow)[8, 8]))
    assert len(set(cardinals)) == 4
    assert np.all(flow_to_rgb(np.zeros((16, 16, 2), dtype=np.float32)) == 0)

    # Error heatmap amplifies localized diffs without raising.
    a = np.zeros((64, 64, 3), dtype=np.uint8)
    b = a.copy()
    b[16:48, 16:48] = 200
    heat = render_error_heatmap(a, b, amplify=5.0)
    assert heat.shape == (64, 64, 3) and heat.dtype == np.uint8
    assert heat[32, 32].mean() > heat[0, 0].mean() + 100.0

    # IFNet flow + occlusion video matching 4N - 3 frames.
    in_frames = _make_animated_frames(n=6, h=64, w=64)
    in_mp4 = tmp_path / "flow_in.mp4"
    _write_test_mp4(in_mp4, in_frames, fps=24.0)
    ifnet = build_model("ifnet", context_frames=2)
    flow_mp4, mask_mp4 = render_flow_video(
        ifnet,
        in_mp4,
        tmp_path / "flow_out.mp4",
        out_mask_path=tmp_path / "mask_out.mp4",
        sync_4x=True,
    )
    assert probe_video(flow_mp4).nb_frames == 4 * 6 - 3
    assert mask_mp4 is not None and probe_video(mask_mp4).nb_frames == 4 * 6 - 3

    for no_flow_arch in ("flavr",):
        bad_flow = tmp_path / f"should_not_exist_{no_flow_arch}.mp4"
        with pytest.raises(ValueError, match="does not expose optical flow tensors"):
            render_flow_video(build_model(no_flow_arch, context_frames=2), in_mp4, bad_flow)
        assert not bad_flow.exists()

    # Multi-panel comparison grid & error heatmap MP4.
    grid_mp4 = render_comparison_grid_video(
        {
            "Input": in_mp4,
            "SlowFlow": flow_mp4,
            "Mask": mask_mp4,
            "InputCopy": in_mp4,
        },
        tmp_path / "compare_grid.mp4",
        banner_height=28,
    )
    grid_meta = probe_video(grid_mp4)
    assert grid_meta.width == 128
    assert grid_meta.height == 2 * (64 + 28)
    assert grid_meta.nb_frames == 6  # min across synchronized inputs

    heat_mp4 = render_error_heatmap_video(in_mp4, flow_mp4, tmp_path / "error_heat.mp4")
    heat_meta = probe_video(heat_mp4)
    assert heat_meta.width == 192
    assert heat_meta.nb_frames == 6

    # Benchmark reports CSV + Markdown + Pareto PNG.
    sample_rows = [
        {
            "arch": "flavr",
            "context_frames": 4,
            "params_m": 10.1,
            "gmacs": 42.3,
            "psnr": 31.2,
            "ssim": 0.941,
            "lpips": 0.042,
            "temporal_flicker": 0.008,
            "output_fps_4x": 140.0,
            "latency_ms_per_interval": 28.5,
            "peak_vram_mb": 420.0,
            "checkpoint_path": "runs/flavr_k4/best_psnr.pt",
        },
        {
            "arch": "ifnet",
            "context_frames": 4,
            "params_m": 10.0,
            "gmacs": 29.8,
            "psnr": 32.4,
            "ssim": 0.955,
            "lpips": 0.031,
            "temporal_flicker": 0.006,
            "output_fps_4x": 195.0,
            "latency_ms_per_interval": 20.5,
            "peak_vram_mb": 310.0,
            "checkpoint_path": "runs/ifnet_k4/best_psnr.pt",
        },
    ]
    csv_p, md_p, png_p = write_benchmark_reports(sample_rows, tmp_path / "reports")
    assert csv_p.is_file() and "ifnet" in csv_p.read_text(encoding="utf-8")
    assert md_p.is_file() and "Benchmark Summary" in md_p.read_text(encoding="utf-8")
    assert png_p.is_file() and png_p.stat().st_size > 10_000


def test_static_background_bleed_suppression() -> None:
    """Static gate locks stationary background stripes while preserving moving regions."""

    class _BleedFlowModel(BaseFrameGenerator):
        supports_flow: bool = True

        def __init__(self) -> None:
            super().__init__(context_frames=4, base_channels=None)
            self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def _forward_at_t(
            self,
            padded_anchors: torch.Tensor,
            t: torch.Tensor,
            cached_context: object = None,
        ) -> ModelOutput:
            _ = cached_context
            b, _, _, h, w = padded_anchors.shape
            i0 = padded_anchors[:, 1]
            # Simulate coarse flow bleed (+8 px x-shift across the entire frame).
            pred = torch.roll(i0, shifts=8, dims=-1)
            flows = torch.zeros(b, 4, h, w, dtype=i0.dtype, device=i0.device)
            flows[:, 0] = -8.0
            flows[:, 2] = 8.0
            return ModelOutput(frames=pred.unsqueeze(1), flows=flows.unsqueeze(1))

    # Crisp stationary keycap-like vertical stripes + localized moving square.
    yy, xx = torch.meshgrid(torch.arange(128), torch.arange(128), indexing="ij")
    stripes = ((xx % 6) < 2).float() * 0.9 + 0.05
    bg = torch.stack([stripes, stripes * 0.9, stripes * 0.8], dim=0)

    def _frame(cx: int) -> torch.Tensor:
        fr = bg.clone()
        fr[:, 64:96, cx - 12 : cx + 12] = 0.75
        return fr

    anchors = torch.stack([_frame(32), _frame(48), _frame(64), _frame(80)], dim=0)
    model = _BleedFlowModel()

    ungated = VideoSlowMoInferencer(
        model, device="cpu", tile_size=None, scene_threshold=None, static_gate=False
    ).interpolate_interval(anchors)[0]
    gated = VideoSlowMoInferencer(
        model, device="cpu", tile_size=None, scene_threshold=None, static_gate=True
    ).interpolate_interval(anchors)[0]

    # Top strip (y in [4, 36]) is 100% stationary background: bleed corrupts ungated, gated locks it.
    static_ref = anchors[1][:, 4:36, 12:116]
    assert float((ungated[1, :, 4:36, 12:116] - static_ref).abs().max()) > 0.5
    assert float((gated[1, :, 4:36, 12:116] - static_ref).abs().max()) < 1e-4
    # Moving square center (y in [68, 92], x in [44, 68]) stays fully ungated.
    assert torch.allclose(gated[:, :, 68:92, 44:68], ungated[:, :, 68:92, 44:68], atol=1e-5)


def test_suppress_static_background_bleed_shadow_and_closed_interior() -> None:
    """Verify soft shadows over static texture still lock against bled flow while closed interiors stay unlocked."""
    from dfg.engine.inferencer import suppress_static_background_bleed

    h, w = 128, 128
    stripes = torch.zeros((3, h, w), dtype=torch.float32)
    stripes[:, :, ::4] = 0.7

    i0 = stripes.clone()
    i1 = stripes.clone()
    # Soft spatial shadow (-0.025 brightness) on top half over static crisp stripes.
    i1[:, 8:52, 12:116] = (i1[:, 8:52, 12:116] - 0.025).clamp(0.0, 1.0)
    # Moving square (y=68..108, x=44..84 -> shifted +20px) with uniform interior in [76..100, 56..72].
    i0[:, 68:108, 40:80] = 0.65
    i1[:, 68:108, 52:92] = 0.65

    anchors = torch.stack([i0, i0, i1, i1], dim=0).unsqueeze(0)  # (1, 4, 3, H, W)
    # Corrupt predictions everywhere (warped stripes + shifted interior marker).
    preds = anchors[:, 1:2].repeat(1, 3, 1, 1, 1)
    preds[:, :, :, 8:52, 12:116] = torch.roll(stripes[:, 8:52, 12:116], shifts=2, dims=-1)
    preds[:, :, :, 82:94, 58:70] = 0.25

    flows = torch.zeros((1, 3, 4, h, w), dtype=torch.float32)
    flows[:, :, 0] = 2.0
    flows[:, :, 2] = -1.0

    gated = suppress_static_background_bleed(anchors, preds, flows=flows)
    static_ref = 0.5 * i0 + 0.5 * i1
    # Shadowed crisp stripes remain locked to static reference despite bled optical flow.
    assert float((gated[0, 1, :, 16:44, 20:108] - static_ref[:, 16:44, 20:108]).abs().max()) < 1e-3
    # Enclosed uniform moving interior (y=84..92, x=60..68) remains unlocked at model prediction.
    assert torch.allclose(gated[0, :, :, 84:92, 60:68], preds[0, :, :, 84:92, 60:68], atol=1e-4)


def test_film_torchscript_adapter_recursive_bisection_and_ui(tmp_path: Path) -> None:
    """Verify TorchScript FILM adapter padding, recursive t=0.5 bisection, video render, and UI helpers."""
    from dfg.app import discover_checkpoint_choices, inspect_checkpoint_for_ui
    from dfg.engine import load_model_from_checkpoint, read_checkpoint_model_spec
    from dfg.models import FILMNet, is_film_alias, is_torchscript_archive

    class _TinyScriptFILM(torch.nn.Module):
        def forward(
            self, x0: torch.Tensor, x1: torch.Tensor, batch_dt: torch.Tensor
        ) -> torch.Tensor:
            w = batch_dt.view(-1, 1, 1, 1).to(dtype=x0.dtype)
            return (1.0 - w) * x0 + w * x1

    pt_path = tmp_path / "film_net_fp16.pt"
    scripted = torch.jit.script(_TinyScriptFILM().eval())
    scripted.save(str(pt_path))

    assert is_film_alias("film") is True
    assert is_film_alias(pt_path) is False
    assert is_torchscript_archive(pt_path) is True
    assert read_checkpoint_model_spec(pt_path) == ("film", 2)
    assert read_checkpoint_model_spec("film") == ("film", 2)

    model, cfg = load_model_from_checkpoint(pt_path, device="cpu")
    assert isinstance(model, FILMNet)
    assert model.arch == "film"
    assert cfg.model.context_frames == 2

    # Non-multiple-of-128 anchors validate internal padding & recursive bisection [0.25, 0.5, 0.75].
    i0 = torch.full((1, 3, 70, 90), 0.2)
    i1 = torch.full((1, 3, 70, 90), 0.6)
    anchors = torch.stack([i0, i1], dim=1)
    out_4x = model.predict_interval(anchors)
    assert out_4x.frames.shape == (1, 3, 3, 70, 90)
    assert torch.allclose(out_4x.frames[:, 0], torch.full_like(i0, 0.3), atol=1e-4)
    assert torch.allclose(out_4x.frames[:, 1], torch.full_like(i0, 0.4), atol=1e-4)
    assert torch.allclose(out_4x.frames[:, 2], torch.full_like(i0, 0.5), atol=1e-4)

    out_t = model.predict_at_t(anchors, 0.25)
    assert out_t.frames.shape == (1, 1, 3, 70, 90)
    assert torch.allclose(out_t.frames[:, 0], torch.full_like(i0, 0.3), atol=1e-4)

    # Full VideoFrameWriter -> VideoSlowMoInferencer -> ffprobe 4N-3 verification.
    in_mp4 = tmp_path / "clip.mp4"
    out_mp4 = tmp_path / "clip_film_4x.mp4"
    with VideoFrameWriter(in_mp4, width=96, height=70, fps=30.0) as writer:
        for idx in range(4):
            frame = np.full((70, 96, 3), fill_value=idx * 40, dtype=np.uint8)
            writer.write_frame(frame)
    res = VideoSlowMoInferencer(model, device="cpu", tile_size=None).interpolate_video(
        in_mp4, out_mp4
    )
    assert res.input_frames == 4 and res.output_frames == 4 * 4 - 3 == 13
    assert probe_video(out_mp4).nb_frames == 13

    # UI discovery & inspection cleanly handle FILM alias & TorchScript archive.
    choices = discover_checkpoint_choices(tmp_path)
    assert "film" in choices and "film-fp32" in choices
    _, k_alias, inter_alias, md_alias = inspect_checkpoint_for_ui("film")
    assert (k_alias, inter_alias) == (2, False) and "FILM" in md_alias
    _, k_pt, inter_pt, md_pt = inspect_checkpoint_for_ui(pt_path)
    assert (k_pt, inter_pt) == (2, False) and "FILM" in md_pt


def test_balanced_clip_sampling_and_report_chart_helpers(tmp_path: Path) -> None:
    """Verify clip-balanced sampling, per-clip metrics, FILM N/A GMACs, and report figures."""
    from dfg.data import HighFPSSequenceDataset
    from dfg.eval import (
        render_per_clip_comparison_chart,
        render_qualitative_comparison_figure,
        render_stride_degradation_chart,
        render_training_curves_chart,
        select_balanced_clip_indices,
    )

    manifest = generate_synthetic_dataset(
        out_dir=tmp_path / "synth_bal",
        num_train=2,
        num_val=1,
        num_test=3,
        num_frames=21,
        height=64,
        width=64,
        seed=7,
    )
    ds = HighFPSSequenceDataset(manifest, split="test", context_frames=4, temporal_stride=4)
    chosen = select_balanced_clip_indices(ds, samples_per_clip=2)
    assert len(chosen) == 6
    assert len({ds.samples[i].clip_id for i in chosen}) == 3

    # Mini checkpoint evaluation with samples_per_clip + per_clip_out
    cfg = load_config(
        "configs/smoke.yaml",
        overrides={
            "model.arch": "ifnet",
            "model.context_frames": 4,
            "data.manifest_path": str(manifest),
            "data.patch_size": 64,
            "data.num_workers": 0,
            "loss.perceptual_weight": 0.0,
            "train.epochs": 1,
            "train.batch_size": 2,
            "train.max_train_batches": 1,
            "train.max_val_batches": 1,
            "train.output_dir": str(tmp_path / "run_bal"),
        },
    )
    train_res = Trainer(cfg, device="cpu", eval_lpips=False).run()

    per_clip: dict[str, dict[str, float]] = {}
    ev = evaluate_checkpoint(
        train_res.last_checkpoint,
        manifest_path=manifest,
        split="test",
        samples_per_clip=2,
        patch_size=64,
        lpips_net="alex",
        device="cpu",
        profile_hw=(64, 64),
        per_clip_out=per_clip,
    )
    assert ev.num_samples == 6
    assert len(per_clip) == 3
    for clip_stats in per_clip.values():
        assert clip_stats["num_samples"] == 2
        assert clip_stats["num_frames"] == 6

    # FILM row with gmacs=0 renders N/A in Markdown and renders Pareto cleanly.
    rows = [
        ev.to_dict(),
        {
            **ev.to_dict(),
            "arch": "film",
            "context_frames": 2,
            "params_m": 33.1,
            "gmacs": 0.0,
            "output_fps_4x": 45.0,
        },
    ]
    _, md_p, pareto_p = write_benchmark_reports(rows, tmp_path / "rep_film")
    assert "| N/A |" in md_p.read_text(encoding="utf-8")
    assert pareto_p.is_file() and pareto_p.stat().st_size > 10_000

    # Render all 4 publication chart helpers.
    p1 = render_stride_degradation_chart(
        {
            "ifnet_k4": {4: {"psnr": 34.2, "lpips": 0.08}, 8: {"psnr": 30.2, "lpips": 0.11}},
            "film": {4: {"psnr": 33.6, "lpips": 0.078}, 8: {"psnr": 29.6, "lpips": 0.108}},
        },
        tmp_path / "stride_deg.png",
        dpi=100,
    )
    p2 = render_training_curves_chart(
        {
            "ifnet_k4": [
                {"epoch": 1, "val/psnr": 30.0, "val/lpips": 0.12},
                {"epoch": 2, "val/psnr": 33.0, "val/lpips": 0.09},
            ],
        },
        tmp_path / "train_curves.png",
        dpi=100,
    )
    p3 = render_per_clip_comparison_chart(
        {"ifnet_k4": per_clip, "film": per_clip},
        tmp_path / "per_clip.png",
        dpi=100,
    )
    dummy_img = np.full((64, 64, 3), 120, dtype=np.uint8)
    p4 = render_qualitative_comparison_figure(
        [
            {
                "title": "clip_0 (s=8)",
                "full_gt": dummy_img,
                "roi": (8, 40, 8, 40),
                "gt_crop": dummy_img[8:40, 8:40],
                "preds": {
                    "FLAVR (K=4)": (dummy_img[8:40, 8:40], 31.2),
                    "IFNet (K=4)": (dummy_img[8:40, 8:40], 33.5),
                },
                "flow_crop": dummy_img[8:40, 8:40],
            }
        ],
        tmp_path / "qual.png",
        dpi=100,
    )
    for chart in (p1, p2, p3, p4):
        assert chart.is_file() and chart.stat().st_size > 5_000
