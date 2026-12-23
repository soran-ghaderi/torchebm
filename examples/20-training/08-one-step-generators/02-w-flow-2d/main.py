r"""Compare rare mode coverage with Drifting.

Two of the eight Gaussian components each carry just 2% of the probability.
Compare W-Flow and Drifting on the same mixture. The reported share for
the two rare modes should be close to 4% in total.

The two losses use different fields to update the generated samples.
W-Flow (Han et al., 2026) uses the gradient flow of the Sinkhorn
divergence. Drifting (Deng et al., 2026) uses attraction and repulsion.
"""

import os

import torch

from torchebm.datasets import GaussianMixtureDataset
from torchebm.losses import DriftingLoss, WFlowLoss
from torchebm.models import MLP

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
N_STEPS = 20 if SMOKE else 20000
GROUP_SIZE = 64
BATCH_SIZE = 16 * GROUP_SIZE
N_SAMPLES = 1000 if SMOKE else 20000
NOISE_DIM = 32

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
ring = GaussianMixtureDataset.ring_centers(6, device=device)
outliers = torch.tensor([[0.0, 3.0], [0.0, -3.0]], device=device)
data = GaussianMixtureDataset(
    n_samples=N_SAMPLES,
    centers=torch.cat([ring, outliers]),
    weights=[0.16] * 6 + [0.02] * 2,
    std=0.05,
)


def generate(model, n):
    return model(torch.randn(n, NOISE_DIM, device=device))


def train(loss_fn):
    torch.manual_seed(0)
    model = MLP(in_dim=NOISE_DIM, out_dim=2, conditioning=None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
    for _ in range(N_STEPS):
        x = generate(model, BATCH_SIZE).unflatten(0, (-1, GROUP_SIZE))
        positive = data.sample(BATCH_SIZE).unflatten(0, (-1, GROUP_SIZE))
        if isinstance(loss_fn, WFlowLoss):
            with torch.no_grad():
                second_batch = generate(model, BATCH_SIZE).unflatten(0, (-1, GROUP_SIZE))
            loss = loss_fn(x, positive, second_batch)
        else:
            loss = loss_fn(x, positive)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model


models = {
    "W-Flow": train(WFlowLoss(reg=0.02, n_iters=10)),
    "drifting": train(DriftingLoss()),
}
torch.manual_seed(1)
samples = {"data": data.get_data()}
with torch.no_grad():
    samples.update({name: generate(model, N_SAMPLES) for name, model in models.items()})
for name, x in samples.items():
    shares, rms = data.mode_statistics(x)
    tv = 0.5 * (shares - data.weights).abs().sum()
    print(f"{name:>8}: total variation {tv:.4f}, small modes {shares[6:].sum():.1%}, RMS distance {rms:.4f}")
