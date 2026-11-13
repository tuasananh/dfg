"""Stage 2 tests for VFI contracts, warping math, capacity parity, gradients, and RTX 4080 VRAM."""

from __future__ import annotations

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

    x5 = torch.rand(2, 4, 3, 64, 128)
    p5, hw5 = pad_to_multiple(x5, multiple=64)
    assert p5.shape == (2, 4, 3, 64, 128)
    assert torch.equal(unpad(p5, hw5), x5)


def test_backward_warp_exact_pixel_shift() -> None:
    torch.manual_seed(0)
    img = torch.zeros(1, 1, 16, 16)
    img[0, 0, 5, 7] = 1.0

    # Zero flow -> exact identity.
    zero_flow = torch.zeros(1, 2, 16, 16)
    assert torch.allclose(backward_warp(img, zero_flow), img, atol=1e-6)

    # At output (y=7, x=4), sample src at (x + dx = 7, y + dy = 5) => dx=+3, dy=-2.
    shift_flow = torch.zeros(1, 2, 16, 16)
    shift_flow[:, 0] = 3.0
    shift_flow[:, 1] = -2.0
    warped = backward_warp(img, shift_flow)
    assert warped[0, 0, 7, 4].item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("arch", ["flavr", "ifnet", "emavfi"])
@pytest.mark.parametrize("context_frames", [2, 4])
def test_model_contracts_parity_and_gradients(arch: str, context_frames: int) -> None:
    torch.manual_seed(42)
    model = build_model(arch=arch, context_frames=context_frames)
    params = count_parameters(model)
    assert 9_000_000 <= params <= 11_500_000, f"{arch} K={context_frames} params={params}"

    # Non-multiple-of-64 resolution test (e.g., 96x112).
    anchors = torch.rand(2, context_frames, 3, 96, 112)
    out_interval = model.predict_interval(anchors, timesteps=(0.25, 0.5, 0.75))
    assert out_interval.frames.shape == (2, 3, 3, 96, 112)
    assert torch.isfinite(out_interval.frames).all()

    if arch == "ifnet":
        assert out_interval.flows is not None and out_interval.flows.shape == (2, 3, 4, 96, 112)
        assert out_interval.masks is not None and out_interval.masks.shape == (2, 3, 1, 96, 112)
        assert 0.0 <= out_interval.masks.min() <= out_interval.masks.max() <= 1.0

    # Verify predict_at_t with batched t and cached encode_context parity.
    t_batch = torch.tensor([0.25, 0.75])
    out_single = model.predict_at_t(anchors, t_batch)
    assert out_single.frames.shape == (2, 1, 3, 96, 112)

    padded_a, _ = pad_to_multiple(anchors, multiple=64)
    ctx = model.encode_context(padded_a)
    out_cached = model.predict_at_t(anchors, t_batch, cached_context=ctx)
    assert torch.allclose(out_single.frames, out_cached.frames, atol=1e-5)

    # Verify every trainable parameter receives finite gradients.
    model.zero_grad(set_to_none=True)
    if model.supports_arbitrary_t:
        loss = model.predict_at_t(anchors, torch.tensor([0.25, 0.75])).frames.square().mean()
    else:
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
    model = build_model(arch=arch, context_frames=context_frames).to(device)
    anchors = torch.rand(4, context_frames, 3, 256, 256, device=device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if model.supports_arbitrary_t:
            out = model.predict_at_t(anchors, torch.full((4,), 0.5, device=device))
        else:
            out = model.predict_interval(anchors)
        loss = out.frames.mean()
    loss.backward()
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    assert peak_mb < 5500.0, (
        f"{arch} K={context_frames} training peak VRAM too high: {peak_mb:.1f} MB"
    )

    del model, anchors, out, loss
    torch.cuda.empty_cache()

    profile = inspect_model_profile(arch=arch, context_frames=context_frames, height=256, width=256)
    assert profile["status"] == "ok"
    assert profile["output_shape"] == [1, 3, 3, 256, 256]
    assert 9.0 <= profile["params_millions"] <= 11.5


def test_estimate_macs_nonzero() -> None:
    m = build_model("ifnet", context_frames=2)
    macs = estimate_macs(m, height=64, width=64)
    assert macs > 0
