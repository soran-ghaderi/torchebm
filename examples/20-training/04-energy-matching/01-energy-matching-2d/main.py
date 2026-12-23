r"""Fit one energy for transport and Langevin sampling.

A single energy guides Gaussian noise towards Two Moons. Training first
fits its negative gradient to transport displacements, then adds
contrastive divergence. The sampler varies the temperature along the path.
"""

import os

import torch

from torchebm.core import TemperatureScheduler
from torchebm.couplings import SinkhornCoupling
from torchebm.datasets import TwoMoonsDataset
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import EnergyMatchingLoss
from torchebm.models import MLP
from torchebm.samplers import LangevinDynamics
from torchebm.utils import energy_matching_inputs

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
FLOW_STEPS, JOINT_STEPS = (20, 5) if SMOKE else (20000, 2000)
LANGEVIN_STEPS = 10 if SMOKE else 200
EPS_MAX = 0.15

device = "cuda" if torch.cuda.is_available() else "cpu"
data = TwoMoonsDataset(n_samples=8000, noise=0.05, seed=0, device=device)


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
        x0, x1 = coupling(torch.randn_like(x1), x1)
        inputs = energy_matching_inputs(
            model, x0, x1, interpolant=path,
            samplers=(sweep, hold) if step >= FLOW_STEPS else None,
            n_steps=LANGEVIN_STEPS,
        )
        loss = loss_fn(*inputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model, sweep


if __name__ == "__main__":
    model, sampler = train()
    x0 = torch.randn(4000, 2, device=device)
    samples = sampler(model, x0, n_steps=LANGEVIN_STEPS)
    distance = data.nearest_distances(samples)
    print(f"Median distance to the data: {distance.median():.3f}")
