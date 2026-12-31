import pytest
import torch

from torchebm.integrators import (
    BackwardEulerMaruyamaIntegrator,
    EulerMaruyamaIntegrator,
    HeunIntegrator,
)


@pytest.fixture(
    params=[EulerMaruyamaIntegrator, BackwardEulerMaruyamaIntegrator, HeunIntegrator]
)
def integrator(request):
    return request.param(device="cpu")


def _zero_drift(x, t):
    return torch.zeros_like(x)


@pytest.mark.parametrize("shape", [(2,), (2, 2), (2, 3, 4, 5)])
def test_step_scales_noise_along_batch_dimension(integrator, shape):
    x = torch.zeros(shape)
    scale = torch.tensor([0.25, 2.0], dtype=torch.float64)
    out = integrator.step(
        {"x": x}, 0.5, drift=_zero_drift, noise_scale=scale, noise=torch.ones_like(x)
    )["x"]
    expected = torch.stack((torch.full_like(x[0], 0.25), torch.full_like(x[1], 2.0)))
    torch.testing.assert_close(out, expected)


def test_integrate_per_sample_noise_matches_scalar_chains(integrator):
    x = torch.zeros(2, 1, 3, 2)

    def run(scale):
        return integrator.integrate(
            {"x": x},
            0.125,
            4,
            drift=_zero_drift,
            noise_scale=scale,
            generator=torch.Generator().manual_seed(37),
        )["x"]

    out = run(torch.tensor([0.0, 1.5]))
    torch.testing.assert_close(out[0], x[0])
    torch.testing.assert_close(out[1], run(1.5)[1])


def test_wrong_batch_length_rejected_even_when_it_matches_features(integrator):
    state = {"x": torch.zeros(2, 3)}
    scale = torch.ones(3)
    with pytest.raises(ValueError, match=r"noise_scale.*\(2,\).*\(3,\)"):
        integrator.step(state, 0.1, drift=_zero_drift, noise_scale=scale)
    with pytest.raises(ValueError, match=r"noise_scale.*\(2,\).*\(3,\)"):
        integrator.integrate(state, 0.1, 2, drift=_zero_drift, noise_scale=scale)


def test_explicit_diffusion_takes_precedence_over_noise_scale(integrator):
    x = torch.zeros(2, 3)
    out = integrator.step(
        {"x": x},
        0.5,
        drift=_zero_drift,
        diffusion=torch.ones_like(x),
        noise_scale=torch.zeros(2),
        noise=torch.ones_like(x),
    )["x"]
    torch.testing.assert_close(out, torch.ones_like(x))
