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

import math
import os

import torch
from torch import nn

from torchebm.losses import DriftingLoss, WFlowLoss

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
N_STEPS = 20 if SMOKE else 20000
GROUP_SIZE = 64
BATCH_SIZE = 16 * GROUP_SIZE
N_SAMPLES = 1000 if SMOKE else 20000
NOISE_DIM = 32

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
angles = torch.arange(6, device=device) * (math.pi / 3)
modes = torch.cat(
    [
        torch.stack([angles.cos(), angles.sin()], dim=1),
        torch.tensor([[0.0, 3.0], [0.0, -3.0]], device=device),
    ]
)
weights = torch.tensor([0.16] * 6 + [0.02] * 2, device=device)


def mixture(n):
    return modes[torch.multinomial(weights, n, replacement=True)] + 0.05 * torch.randn(n, 2, device=device)


class MLP(nn.Module):
    def __init__(self, in_dim=NOISE_DIM, hidden=256, out_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z):
        return self.net(z)


def generate(model, n):
    return model(torch.randn(n, NOISE_DIM, device=device))


w_flow_loss = WFlowLoss(reg=0.02, n_iters=10)
drifting_loss = DriftingLoss()


def w_flow_step(model, x, positive):
    with torch.no_grad():
        second_batch = generate(model, BATCH_SIZE).unflatten(0, (-1, GROUP_SIZE))
    return w_flow_loss(x, positive, second_batch)


def drifting_step(model, x, positive):
    return drifting_loss(x, positive)


def train(loss_step):
    torch.manual_seed(0)
    model = MLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
    for _ in range(N_STEPS):
        x = generate(model, BATCH_SIZE).unflatten(0, (-1, GROUP_SIZE))
        loss = loss_step(model, x, mixture(BATCH_SIZE).unflatten(0, (-1, GROUP_SIZE)))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model


def scores(x):
    """Total variation distance of the mode shares, share on the small modes, and RMS distance to the nearest mode."""
    distance, nearest = torch.cdist(x, modes).min(dim=1)
    shares = torch.bincount(nearest, minlength=len(modes)) / len(x)
    return (
        0.5 * (shares - weights).abs().sum().item(),
        shares[6:].sum().item(),
        distance.square().mean().sqrt().item(),
    )


models = {"W-Flow": train(w_flow_step), "drifting": train(drifting_step)}
torch.manual_seed(1)
samples = {"data": mixture(N_SAMPLES)}
with torch.no_grad():
    samples.update({name: generate(model, N_SAMPLES) for name, model in models.items()})
for name, x in samples.items():
    tv, small, rms = scores(x)
    print(f"{name:>8}: total variation {tv:.4f}, small modes {small:.1%}, RMS distance {rms:.4f}")
