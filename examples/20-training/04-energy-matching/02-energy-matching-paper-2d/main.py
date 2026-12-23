r"""Estimate local dimension and test pairwise repulsion.

The [Energy Matching experiments](https://arxiv.org/abs/2504.10612) transport
a Gaussian mixture to Two Moons. The energy Hessian gives an estimate of
local dimension. For the diversity comparison, 64 chains start at the same
point. Compare their mean pairwise distance with and without repulsion.

Run [`plot.py`](plot.py) to inspect the trajectories, Hessian spectrum and final samples.
"""

import os

import torch
from torch.func import hessian, vmap

from torchebm.core import TemperatureScheduler
from torchebm.couplings import SinkhornCoupling
from torchebm.datasets import GaussianMixtureDataset, TwoMoonsDataset
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import EnergyMatchingLoss
from torchebm.models import MLP, RepulsiveInteraction
from torchebm.samplers import LangevinDynamics
from torchebm.utils import energy_matching_inputs

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
FLOW_STEPS, JOINT_STEPS = (20, 5) if SMOKE else (20000, 2000)
LANGEVIN_STEPS = 10 if SMOKE else 200
EPS_MAX = 0.15

device = "cuda" if torch.cuda.is_available() else "cpu"
source = GaussianMixtureDataset(
    n_samples=8000, n_components=8, std=0.1, radius=2.5, seed=0, device=device
)
data = TwoMoonsDataset(n_samples=8000, noise=0.05, seed=1, device=device)


def train():
    model = MLP(in_dim=2, conditioning=None, prediction_type="energy").to(device)
    coupling = SinkhornCoupling(reg=0.01)
    path = LinearInterpolant()
    loss_fn = EnergyMatchingLoss(cd_trim_fraction=0.0, cd_clamp=None)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    temperature = TemperatureScheduler(epsilon_max=EPS_MAX, n_steps=LANGEVIN_STEPS)
    sweep = LangevinDynamics(step_size=0.01, noise_scale=temperature)
    hold = LangevinDynamics(step_size=0.01, noise_scale=EPS_MAX**0.5)

    for step in range(FLOW_STEPS + JOINT_STEPS):
        x1 = data.get_batch(128)
        x0 = source.get_batch(128)
        x0, x1 = coupling(x0, x1)
        inputs = energy_matching_inputs(
            model, x0, x1, interpolant=path,
            samplers=(sweep, hold) if step >= FLOW_STEPS else None,
            n_steps=LANGEVIN_STEPS,
        )
        loss = loss_fn(*inputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model, sweep, hold


def hessian_eigs(model, points):
    """Eigenvalues of the energy Hessian at each point."""

    def energy(x):
        return model(x.unsqueeze(0)).squeeze(0)

    return torch.linalg.eigvalsh(vmap(hessian(energy))(points)).detach()


if __name__ == "__main__":
    model, sampler, hold = train()
    x0 = source.get_batch(4000, replacement=False)
    samples = sampler(model, x0, n_steps=LANGEVIN_STEPS)
    distance = data.nearest_distances(samples)
    print(f"Median distance to the data: {distance.median():.3f}")

    eig = hessian_eigs(model, data.get_data()[:512])
    rank = (eig > 0.3 * eig[:, 1:].clamp(min=1e-6)).sum(dim=1)
    print(f"Mean local dimension: {(2.0 - rank).mean():.2f}")

    x_seed = data.get_data()[:1].expand(64, -1).contiguous()
    repulsive = RepulsiveInteraction(model, sigma_w=4.0, strength=0.15)
    for name, potential in (("plain", model), ("repulsive", repulsive)):
        chains = hold(potential, x_seed, n_steps=LANGEVIN_STEPS)
        print(f"{name} mean pairwise distance: {torch.pdist(chains).mean():.2f}")
