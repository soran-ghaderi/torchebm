r"""Resume negative chains from a replay buffer.

A replay buffer stores the endpoints of the Langevin chains.
Sampling the next batch of negatives from that buffer lets a chain
explore beyond the ten steps available in a single update.

The buffer randomly restarts a fraction of chains from noise, as in
Du and Mordatch (2019).
"""

import os

import torch

from torchebm.datasets import TwoMoonsDataset
from torchebm.losses import ContrastiveDivergenceLoss
from torchebm.models import MLP
from torchebm.samplers import LangevinDynamics
from torchebm.utils import ReplayBuffer

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
N_STEPS = 20 if SMOKE else 1000

data = TwoMoonsDataset(n_samples=3000, noise=0.05, seed=0)

model = MLP(
    in_dim=2, hidden_dim=128, depth=2, conditioning=None, prediction_type="energy"
)
sampler = LangevinDynamics(step_size=0.1, noise_scale=1.0)
loss_fn = ContrastiveDivergenceLoss()
buffer = ReplayBuffer(capacity=8192, sample_shape=(2,))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(N_STEPS):
    batch = data.get_batch(256)
    negatives = sampler(model, buffer.sample(256), n_steps=10)
    buffer.add(negatives)
    loss = loss_fn(model(batch), model(negatives))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 200 == 0:
        print(f"step {step:4d}  loss {loss.item():+.3f}")
