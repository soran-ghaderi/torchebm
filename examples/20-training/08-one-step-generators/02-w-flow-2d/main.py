"""W-Flow in 2D: mode coverage of a one-step generator.

W-Flow (Han et al., 2026) trains a generator x = f(z) along the Wasserstein
gradient flow of the Sinkhorn divergence: the loss regresses each generated
sample onto its detached value moved by V = T(q, p) - T(q, q'), the
difference of the barycentric projections of entropic transport plans onto
the data and onto an independent second batch of generated samples
(Eqs. 13 and 14). Each plan moves all of the generated mass, so the field
also reaches modes that hold few samples. The paper shows this on a mixture
of six large, concentrated modes and two small, distant ones, where Drifting
models (Deng et al., 2026) drop the small modes (Sec. 4.3, Fig. 6a). The
mixture is not published; here six modes of weight 0.16 on the unit circle
and two of weight 0.02 at (0, 3) and (0, -3), all with standard deviation
0.05. Both generators are the MLP of the drifting example, trained with the
hyperparameters of the paper's FFHQ latent experiments (App. C): groups of 64
generated and 64 data samples, regularization 0.02 with 10 Sinkhorn
iterations, AdamW with learning rate 2e-4 and betas (0.9, 0.95), and
gradients clipped at 5.0; 16 groups per step for 20,000 steps, the length of
the paper's toy runs. The drifting loss uses its defaults.

Samples are scored by the total variation distance between the share of
samples nearest to each mode and its weight, by the share on the two small
modes (4% of the data), and by the root-mean-square distance to the nearest
mode.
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
