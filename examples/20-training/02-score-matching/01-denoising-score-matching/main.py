r"""Fit the score of noisy Two Moons data.

Add Gaussian noise to Two Moons and fit the score by differentiating
a scalar energy. The script compares energies on data and random points
before running Langevin dynamics with the trained model.

For Gaussian perturbations, the target score is `-noise / sigma`
(Vincent, 2011).
"""

import os

import torch

from torchebm.datasets import TwoMoonsDataset
from torchebm.losses import DenoisingScoreMatchingLoss
from torchebm.models import MLP, energy_gradient
from torchebm.samplers import LangevinDynamics

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
N_STEPS = 20 if SMOKE else 2000
SAMPLE_STEPS = 20 if SMOKE else 500

data = TwoMoonsDataset(n_samples=3000, noise=0.05, seed=0)

model = MLP(
    in_dim=2, hidden_dim=128, depth=2, conditioning=None, prediction_type="energy"
)
loss_fn = DenoisingScoreMatchingLoss()
sigma = 0.1
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(N_STEPS):
    batch = data.get_batch(256)
    noise = torch.randn_like(batch)
    noisy = (batch + sigma * noise).requires_grad_()
    score = -energy_gradient(model(noisy), noisy, create_graph=True)
    loss = loss_fn(score, -noise / sigma)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 400 == 0:
        print(f"step {step:4d}  loss {loss.item():.3f}")

x_random = torch.rand(2000, 2) * 4 - torch.tensor([1.5, 1.0])
with torch.no_grad():
    energy_data = model(data.get_data())
    energy_random = model(x_random)
print(f"E(data) = {energy_data.mean():.2f}   E(random box) = {energy_random.mean():.2f}")

sampler = LangevinDynamics(step_size=0.01, noise_scale=0.3)
samples = sampler(model, torch.randn(2000, 2), n_steps=SAMPLE_STEPS)
print("sampled from the DSM energy:", tuple(samples.shape))
