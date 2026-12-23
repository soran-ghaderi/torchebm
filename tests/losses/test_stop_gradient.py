import pytest
import torch
from torch.testing import assert_close

from torchebm.losses import StopGradientLoss
from torchebm.losses.functional import meanflow_loss, stop_gradient_loss

BATCH = 6


def _target(x, scale, shift):
    return scale * torch.tanh(x) + shift


def _meanflow_target(u, du_ds, velocity, s, t):
    return velocity + (t - s).view(-1, 1, 1, 1) * du_ds


def _energy(x):
    return x.pow(4).flatten(1).sum(1) / 4


def _gradient_descent_target(x, step_size):
    assert not x.requires_grad
    x.requires_grad_(True)
    (grad,) = torch.autograd.grad(_energy(x).sum(), x)
    return x - step_size * grad


def _inputs(dtype=torch.float64, device="cpu"):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(BATCH, 3, 4, generator=g, dtype=torch.float64)
    scale = torch.rand(BATCH, 1, 1, generator=g, dtype=torch.float64)
    shift = torch.randn(3, 4, generator=g, dtype=torch.float64)
    return (t.to(device, dtype) for t in (x, scale, shift))


def test_output_gradient_is_twice_the_error():
    x, scale, shift = _inputs()
    x.requires_grad_(True)
    loss = StopGradientLoss(_target, reduction="sum")(x, scale, shift=shift)
    (grad,) = torch.autograd.grad(loss, x)
    error = x.detach() - _target(x.detach(), scale, shift)
    assert_close(loss, error.square().sum(), rtol=1e-12, atol=0)
    assert_close(grad, 2 * error, rtol=1e-12, atol=0)


def test_matches_meanflow_loss_without_adaptive_weight():
    g = torch.Generator().manual_seed(1)
    u, du_ds, velocity = (torch.randn(BATCH, 3, 4, 4, generator=g, dtype=torch.float64) for _ in range(3))
    s, t = torch.rand(2, BATCH, generator=g, dtype=torch.float64).sort(0).values
    u.requires_grad_(True)
    loss = StopGradientLoss(_meanflow_target)(u, du_ds, velocity, s, t)
    expected = meanflow_loss(u, du_ds, velocity, s, t, p=0.0)
    assert_close(loss, expected, rtol=1e-12, atol=0)
    assert_close(torch.autograd.grad(loss, u)[0], torch.autograd.grad(expected, u)[0], rtol=1e-12, atol=0)


def test_target_gets_the_detached_output_and_may_use_autograd():
    x, _, _ = _inputs()
    x.requires_grad_(True)
    loss = StopGradientLoss(_gradient_descent_target, reduction="sum")(x, 0.1)
    (grad,) = torch.autograd.grad(loss, x)
    assert_close(grad, 0.2 * x.detach().pow(3), rtol=1e-12, atol=1e-15)


def test_reductions_and_weight():
    x, scale, shift = _inputs()
    target = _target(x, scale, shift)
    per_sample = StopGradientLoss(_target, reduction="none")(x, scale, shift)
    assert per_sample.shape == (BATCH,)
    assert_close(StopGradientLoss(_target)(x, scale, shift), per_sample.mean())
    assert_close(StopGradientLoss(_target, reduction="sum")(x, scale, shift), per_sample.sum())
    weight = torch.rand(BATCH, dtype=x.dtype)
    assert_close(stop_gradient_loss(x, target, weight, reduction="none"), weight * per_sample)


def test_no_gradient_flows_into_the_target():
    x, scale, shift = _inputs()
    x.requires_grad_(True)
    target = _target(x, scale, shift)
    (grad,) = torch.autograd.grad(stop_gradient_loss(x, target, reduction="sum"), x)
    assert_close(grad, 2 * (x - target).detach(), rtol=1e-12, atol=0)


def test_compiles_without_graph_breaks():
    x, scale, shift = _inputs(dtype=torch.float32)
    loss_fn = StopGradientLoss(_target)
    compiled = torch.compile(loss_fn, backend="eager", fullgraph=True)
    assert_close(compiled(x, scale, shift=shift), loss_fn(x, scale, shift=shift))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compile", [False, True], ids=["eager", "compiled"])
def test_cuda_bf16_autocast_matches_float64(compile):
    torch._dynamo.reset()
    x, scale, shift = _inputs(dtype=torch.bfloat16, device="cuda")
    x.requires_grad_(True)
    loss_fn = StopGradientLoss(_target)
    step = torch.compile(loss_fn, fullgraph=True) if compile else loss_fn
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = step(x, scale, shift=shift)
    (grad,) = torch.autograd.grad(loss, x)
    x64, scale64, shift64 = (t.detach().double().cpu() for t in (x, scale, shift))
    error = x64 - _target(x64, scale64, shift64)
    assert loss.dtype == torch.float32
    assert_close(loss.double().cpu(), error.square().flatten(1).sum(1).mean(), rtol=1e-2, atol=0)
    assert_close(grad.double().cpu(), 2 * error / BATCH, rtol=2e-2, atol=1e-2 * error.abs().max().item() / BATCH)
