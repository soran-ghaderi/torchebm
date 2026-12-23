r"""Measure distance to Two Moons after 1, 2 and 4 steps.

MeanFlow learns the average velocity over a time interval. A single step
spans the full path from noise to Two Moons. The script splits that
interval into two and four steps using the same model and initial noise.

The time derivative in the MeanFlow objective (Geng et al., 2025)
is a Jacobian-vector product computed by `average_velocity_jvp`.
"""

import os

import torch

from torchebm.datasets import TwoMoonsDataset
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import MeanFlowLoss
from torchebm.models import MLP
from torchebm.samplers import FlowMapSampler
from torchebm.utils import average_velocity_jvp, sample_time_pairs

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
N_STEPS = 20 if SMOKE else 6000
N_GEN = 128 if SMOKE else 2000
BATCH_SIZE = 256


torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
data = TwoMoonsDataset(n_samples=4000, noise=0.05, seed=0, device=device)
model = MLP(in_dim=2, prediction_type="average_velocity").to(device)
path = LinearInterpolant()
loss_fn = MeanFlowLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.95))

for _ in range(N_STEPS):
    x1 = data.get_batch(BATCH_SIZE)
    s, t = sample_time_pairs(BATCH_SIZE, device=device)
    x_s, v = path(torch.randn_like(x1), x1, s)
    u, du_ds = average_velocity_jvp(model, x_s, s, t, v)
    loss = loss_fn(u, du_ds, v, s, t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.manual_seed(1)
x0 = torch.randn(N_GEN, 2, device=device)
sampler = FlowMapSampler(prediction_type="average_velocity")
for n_steps in (1, 2, 4):
    samples = sampler(model, x0, n_steps=n_steps)
    print(f"{n_steps:3d} steps: median dist to data {data.nearest_distances(samples).median():.3f}")
