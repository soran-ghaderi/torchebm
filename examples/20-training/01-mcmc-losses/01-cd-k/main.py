r"""Initialise each Langevin chain at a training point.

Train an energy model on Two Moons. Each negative starts at a data point
and takes ten Langevin steps. The printed loss is the mean energy
difference between the data and these negatives.
"""

import os

import torch

from torchebm.datasets import TwoMoonsDataset
from torchebm.losses import ContrastiveDivergenceLoss
from torchebm.models import MLP
from torchebm.samplers import LangevinDynamics

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
N_STEPS = 20 if SMOKE else 1000

data = TwoMoonsDataset(n_samples=3000, noise=0.05, seed=0)


def train():
    model = MLP(
        in_dim=2, hidden_dim=128, depth=2, conditioning=None, prediction_type="energy"
    )
    sampler = LangevinDynamics(step_size=0.1, noise_scale=1.0)
    loss_fn = ContrastiveDivergenceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for step in range(N_STEPS):
        batch = data.get_batch(256)
        negatives = sampler(model, batch, n_steps=10)
        loss = loss_fn(model(batch), model(negatives))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            print(f"step {step:4d}  loss {loss.item():+.3f}")
    return model


if __name__ == "__main__":
    train()
