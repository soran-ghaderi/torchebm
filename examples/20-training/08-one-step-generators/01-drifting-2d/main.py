r"""Estimate the probability of each checkerboard square.

The generator maps noise to a checkerboard in one forward pass.
Check the fraction of points on occupied squares, then the range across
squares. A model can put every point on a valid square and still miss several squares.

The drifting field (Deng et al., 2026) attracts generated samples
towards the data and repels them from one another.
"""

import os

import torch

from torchebm.datasets import CheckerboardDataset
from torchebm.losses import DriftingLoss
from torchebm.models import MLP

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
N_STEPS = 20 if SMOKE else 2000
BATCH_SIZE = 256 if SMOKE else 2048
GROUP_SIZE = 64
N_GEN = 1000 if SMOKE else 20000
NOISE_DIM = 32

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
data = CheckerboardDataset(
    n_samples=N_GEN, range_limit=1.0, cell_size=0.5, parity="even", noise=0.05, device=device
)
model = MLP(in_dim=NOISE_DIM, out_dim=2, conditioning=None).to(device)
loss_fn = DriftingLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for _ in range(N_STEPS):
    x = model(torch.randn(BATCH_SIZE, NOISE_DIM, device=device))
    positive = data.sample(BATCH_SIZE)
    loss = loss_fn(x.unflatten(0, (-1, GROUP_SIZE)), positive.unflatten(0, (-1, GROUP_SIZE)))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.manual_seed(1)
with torch.no_grad():
    generated = model(torch.randn(N_GEN, NOISE_DIM, device=device))
for name, samples in (("data", data.get_data()), ("one step", generated)):
    shares = data.cell_fractions(samples)
    print(
        f"{name:>8}: {shares.sum():.1%} on the occupied squares, "
        f"{shares.min():.1%} to {shares.max():.1%} per square"
    )
