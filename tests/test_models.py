"""Stage 2 tests for VFI contracts, warping math, capacity parity, gradients, and RTX 4080 VRAM."""

from __future__ import annotations

import gc

import pytest
import torch

from dfg.mcp_server import inspect_model_profile
from dfg.models import build_model, count_parameters
from dfg.models.base import (
    backward_warp,
    estimate_macs,
    pad_to_multiple,
    unpad,
)


def test_pad_and_unpad_4d_and_5d() -> None:
    x4 = torch.rand(2, 3, 100, 130)
    p4, hw4 = pad_to_multiple(x4, multiple=64)
    assert p4.shape == (2, 3, 128, 192)
    assert torch.equal(unpad(p4, hw4), x4)

    x5 = torch.rand(2, 4, 3, 137, 211)
    p5, hw5 = pad_to_multiple(x5, multiple=64)
    assert p5.shape == (2, 4, 3, 192, 256)
    assert torch.equal(unpad(p5, hw5), x5)

    x5_thin = torch.rand(1, 2, 3, 65, 1)
    p5_thin, hw_thin = pad_to_multiple(x5_thin, multiple=64)
    assert p5_thin.shape == (1, 2, 3, 128, 64)
    assert torch.equal(unpad(p5_thin, hw_thin), x5_thin)


def test_backward_warp_exact_pixel_shift_fp32_and_bf16() -> None:
    for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-2)):
        img = torch.zeros(1, 1, 64, 64, dtype=dtype)
        img[0, 0, 20, 45] = 1.0

        # Zero flow must be near-exact identity across the entire frame even in bf16 (avoid 1-ULP grid error).
        ramp = torch.linspace(0.0, 1.0, 64 * 64, dtype=dtype).view(1, 1, 64, 64)
        zero_flow = torch.zeros(1, 2, 64, 64, dtype=dtype)
        assert torch.allclose(backward_warp(ramp, zero_flow), ramp, atol=1e-5)

        # At output (y=23, x=41), sample src at (x + dx = 45, y + dy = 20) => dx=+4, dy=-3.
        shift_flow = torch.zeros(1, 2, 64, 64, dtype=dtype)
        shift_flow[:, 0] = 4.0
        shift_flow[:, 1] = -3.0
        warped = backward_warp(img, shift_flow)
        assert warped.dtype == dtype
        assert warped[0, 0, 23, 41].float().item() == pytest.approx(1.0, abs=atol)


def test_validation_and_error_paths() -> None:
    with pytest.raises(ValueError, match="Unsupported arch"):
        build_model("unknown", context_frames=2)
    with pytest.raises(ValueError, match="context_frames"):
        build_model("ifnet", context_frames=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="base_channels"):
        build_model("flavr", context_frames=2, base_channels=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="base_channels"):
        build_model("emavfi", context_frames=4, base_channels=0)

    model = build_model("ifnet", context_frames=2)
    anchors = torch.rand(1, 2, 3, 64, 64)
    with pytest.raises(ValueError, match="non-empty"):
        model.predict_interval(anchors, timesteps=())
    with pytest.raises(ValueError, match="bool"):
        model.predict_at_t(anchors, True)
    with pytest.raises(ValueError, match="Invalid IFNet cached_context"):
        model.predict_at_t(anchors, 0.5, cached_context=("bad",))

    emavfi = build_model("emavfi", context_frames=2)
    with pytest.raises(ValueError, match="Invalid EMAVFINet cached_context"):
        emavfi.predict_at_t(anchors, 0.5, cached_context=("bad",))


@pytest.mark.parametrize("arch", ["flavr", "ifnet", "emavfi"])
@pytest.mark.parametrize("context_frames", [2, 4])
def test_model_contracts_parity_and_gradients(arch: str, context_frames: int) -> None:
    torch.manual_seed(42)
    model = build_model(arch=arch, context_frames=context_frames)
    assert model.supports_flow is (arch in {"ifnet", "emavfi"})
    params = count_parameters(model)
    assert 8_500_000 <= params <= 12_000_000, f"{arch} K={context_frames} params={params}"

    # Non-multiple-of-64 resolution test (e.g., 96x112) + single-window 64x64 edge case.
    for hw in ((96, 112), (64, 64)):
        anchors = torch.rand(2, context_frames, 3, hw[0], hw[1])
        out_interval = model.predict_interval(anchors, timesteps=(0.25, 0.5, 0.75))
        assert out_interval.frames.shape == (2, 3, 3, hw[0], hw[1])
        assert torch.isfinite(out_interval.frames).all()

        out_t25 = model.predict_at_t(anchors, 0.25)
        assert torch.allclose(out_interval.frames[:, 0:1], out_t25.frames, atol=1e-5)
        if model.supports_flow:
            assert out_interval.flows is not None and out_t25.flows is not None
            assert torch.allclose(out_interval.flows[:, 0:1], out_t25.flows, atol=1e-5)
            assert out_interval.masks is not None and out_t25.masks is not None
            assert torch.allclose(out_interval.masks[:, 0:1], out_t25.masks, atol=1e-5)

    anchors = torch.rand(2, context_frames, 3, 96, 112)
    out_interval = model.predict_interval(anchors, timesteps=(0.25, 0.5, 0.75))
    if model.supports_flow:
        assert out_interval.flows is not None and out_interval.flows.shape == (2, 3, 4, 96, 112)
        assert torch.isfinite(out_interval.flows).all()
        assert out_interval.masks is not None and out_interval.masks.shape == (2, 3, 1, 96, 112)
        assert torch.isfinite(out_interval.masks).all()
        assert 0.0 <= out_interval.masks.min() <= out_interval.masks.max() <= 1.0
    else:
        assert out_interval.flows is None and out_interval.masks is None

    # Verify predict_at_t with batched t, flows/masks on single step, and cached encode_context parity.
    t_batch = torch.tensor([0.25, 0.75])
    out_single = model.predict_at_t(anchors, t_batch)
    assert out_single.frames.shape == (2, 1, 3, 96, 112)
    if model.supports_flow:
        assert out_single.flows is not None and out_single.flows.shape == (2, 1, 4, 96, 112)
        assert torch.isfinite(out_single.flows).all()
        assert out_single.masks is not None and out_single.masks.shape == (2, 1, 1, 96, 112)
        assert torch.isfinite(out_single.masks).all()
        assert 0.0 <= out_single.masks.min() <= out_single.masks.max() <= 1.0
    else:
        assert out_single.flows is None and out_single.masks is None

    padded_a, _ = pad_to_multiple(anchors, multiple=64)
    ctx = model.encode_context(padded_a)
    out_cached = model.predict_at_t(anchors, t_batch, cached_context=ctx)
    assert torch.allclose(out_single.frames, out_cached.frames, atol=1e-5)
    if model.supports_flow:
        assert out_single.flows is not None and out_cached.flows is not None
        assert torch.allclose(out_single.flows, out_cached.flows, atol=1e-5)
        assert out_single.masks is not None and out_cached.masks is not None
        assert torch.allclose(out_single.masks, out_cached.masks, atol=1e-5)

    if arch == "flavr":
        custom_out = model.predict_interval(anchors, timesteps=(0.2, 0.8))
        assert custom_out.frames.shape == (2, 2, 3, 96, 112)
        near_grid = model.predict_interval(anchors, timesteps=(0.25004, 0.50004, 0.75004))
        assert not torch.equal(near_grid.frames, out_interval.frames)

    # Verify every trainable parameter receives finite gradients through predict_interval.
    model.zero_grad(set_to_none=True)
    loss = model.predict_interval(anchors).frames.square().mean()
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad for {name} in {arch} K={context_frames}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


@pytest.mark.parametrize("arch", ["flavr", "ifnet", "emavfi"])
@pytest.mark.parametrize("context_frames", [2, 4])
def test_gpu_bf16_vram_budget_and_mcp_profile(arch: str, context_frames: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for RTX 4080 VRAM budget verification")

    device = torch.device("cuda")
    model = anchors = out = loss = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        model = build_model(arch=arch, context_frames=context_frames).to(device)
        anchors = torch.rand(4, context_frames, 3, 256, 256, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if model.supports_arbitrary_t:
                out = model.predict_at_t(anchors, torch.full((4,), 0.5, device=device))
            else:
                out = model.predict_interval(anchors)
            assert torch.isfinite(out.frames).all()
            loss = out.frames.mean()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Non-finite bf16 grad for {name}"
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        assert peak_mb < 5500.0, (
            f"{arch} K={context_frames} training peak VRAM too high: {peak_mb:.1f} MB"
        )
    finally:
        del model, anchors, out, loss
        gc.collect()
        torch.cuda.empty_cache()

    profile = inspect_model_profile(arch=arch, context_frames=context_frames, height=256, width=256)
    assert profile["status"] == "ok"
    assert profile["output_shape"] == [1, 3, 3, 256, 256]
    assert 8.5 <= profile["params_millions"] <= 12.0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for RTX 4080 bf16 VRAM verification",
)
@pytest.mark.parametrize(
    ("arch", "context_frames", "max_vram_mb"),
    [
        ("ifnet", 2, 7500.0),
        ("ifnet", 4, 7500.0),
        ("emavfi", 2, 9500.0),
        ("emavfi", 4, 9500.0),
        ("flavr", 2, 9500.0),
    ],
)
def test_gpu_1080p_untiled_bf16_vram(
    arch: str,
    context_frames: int,
    max_vram_mb: float,
) -> None:
    device = torch.device("cuda")
    model = anchors = out = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        model = build_model(arch=arch, context_frames=context_frames).to(device).eval()
        anchors = torch.rand(1, context_frames, 3, 1080, 1920, device=device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.predict_interval(anchors, timesteps=(0.25, 0.5, 0.75))
        torch.cuda.synchronize(device)
        assert out.frames.shape == (1, 3, 3, 1080, 1920)
        assert torch.isfinite(out.frames).all()
        if model.supports_flow:
            assert out.flows is not None and out.flows.shape == (1, 3, 4, 1080, 1920)
            assert torch.isfinite(out.flows).all()
            assert out.masks is not None and out.masks.shape == (1, 3, 1, 1080, 1920)
            assert torch.isfinite(out.masks).all()
            assert 0.0 <= out.masks.min() <= out.masks.max() <= 1.0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        assert peak_mb < max_vram_mb, (
            f"{arch} K={context_frames} 1080p untiled bf16 peak {peak_mb:.1f} MB >= {max_vram_mb} MB"
        )
    finally:
        del model, anchors, out
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for RTX 4080 bf16 VRAM verification",
)
@pytest.mark.parametrize(
    ("arch", "context_frames", "max_vram_mb"),
    [
        ("ifnet", 2, 9500.0),
        ("ifnet", 4, 9500.0),
        ("emavfi", 2, 9500.0),
        ("emavfi", 4, 9500.0),
        ("flavr", 2, 9500.0),
        ("flavr", 4, 10000.0),
    ],
)
def test_gpu_384_train_bf16_vram(
    arch: str,
    context_frames: int,
    max_vram_mb: float,
) -> None:
    device = torch.device("cuda")
    model = anchors = out = loss = None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        model = build_model(arch=arch, context_frames=context_frames).to(device).train()
        anchors = torch.rand(4, context_frames, 3, 384, 384, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if model.supports_arbitrary_t:
                out = model.predict_at_t(anchors, torch.full((4,), 0.5, device=device))
            else:
                out = model.predict_interval(anchors)
            assert torch.isfinite(out.frames).all()
            loss = out.frames.mean()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Non-finite bf16 grad for {name}"
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        assert peak_mb < max_vram_mb, (
            f"{arch} K={context_frames} 384x384 bs=4 bf16 train peak {peak_mb:.1f} MB >= {max_vram_mb} MB"
        )
    finally:
        del model, anchors, out, loss
        gc.collect()
        torch.cuda.empty_cache()


def test_estimate_macs_all_archs_and_cross_device() -> None:
    macs_by_arch: dict[str, int] = {}
    for arch in ("flavr", "ifnet", "emavfi"):
        m = build_model(arch, context_frames=2)
        macs_by_arch[arch] = estimate_macs(m, height=64, width=64)
        assert macs_by_arch[arch] > 0
    if torch.cuda.is_available():
        m_cpu = build_model("emavfi", context_frames=2)
        macs_gpu = estimate_macs(m_cpu, height=64, width=64, device=torch.device("cuda"))
        assert macs_gpu > 0
        assert next(m_cpu.parameters()).device.type == "cpu"


def test_ifnet_and_emavfi_coarse_flow_head_downsampling_and_scale() -> None:
    """Verify 4x stride-2 flow heads reach H/32 and maintain 8.5M-12.0M capacity parity."""
    for arch in ("flavr", "ifnet", "emavfi"):
        for k in (2, 4):
            model = build_model(arch, context_frames=k)
            params = count_parameters(model)
            assert 8_500_000 <= params <= 12_000_000, f"{arch} K={k} params={params}"

    anchors = torch.rand(1, 4, 3, 256, 256)
    for arch, heads_fn in (
        ("ifnet", lambda m: list(m.blocks)),
        ("emavfi", lambda m: [m.flow_head_s3, m.flow_head_s2, m.flow_head_s1]),
    ):
        model = build_model(arch, context_frames=4).eval()
        heads = heads_fn(model)
        assert heads
        for head in heads:
            stride2_convs = [
                mod
                for mod in head.down.modules()
                if isinstance(mod, torch.nn.Conv2d) and mod.stride == (2, 2)
            ]
            assert len(stride2_convs) == 2
            assert isinstance(head.up_head, torch.nn.ConvTranspose2d)
            assert head.up_head.kernel_size == (4, 4)
            assert head.up_head.stride == (4, 4)

        seen_hw: list[tuple[int, int]] = []
        hook = (
            heads[0]
            .blocks[0]
            .register_forward_hook(
                lambda _mod, inp, _out, hw=seen_hw: hw.append(
                    (int(inp[0].shape[-2]), int(inp[0].shape[-1]))
                )
            )
        )
        try:
            with torch.no_grad():
                _ = model.predict_at_t(anchors, 0.5)
        finally:
            hook.remove()
        assert seen_hw == [(256 // 32, 256 // 32)]
