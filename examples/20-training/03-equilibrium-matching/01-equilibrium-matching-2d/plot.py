"""Optional visualization for equilibrium-matching (needs: pip install matplotlib).

Trains the implicit field and the explicit energy, then plots the samplers side
by side: ODE integration and gradient descent on the field both reach the data,
and RepulsiveInteraction around the energy spreads chains started from
one point along the manifold.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from main import SMOKE, train
from torchebm.models import MLP, RepulsiveInteraction
from torchebm.samplers import GradientDescentSampler, ODESampler

steps = 20 if SMOKE else 3000
model = MLP(in_dim=2, depth=2, conditioning=None)
data = train(model, steps).get_data()
energy_model = MLP(in_dim=2, depth=2, conditioning=None, prediction_type="energy")
train(energy_model, steps)
x0 = torch.randn(4000, 2)

samples_ode = ODESampler(integrator="euler")(model, x0, n_steps=100)
samples_gd = GradientDescentSampler(step_size=0.05, prediction_type="velocity")(
    model, x0, n_steps=200
)

x_seed = torch.tensor([0.5, 1.6]) + 1e-3 * torch.randn(64, 2)
interaction_model = RepulsiveInteraction(energy_model, sigma_w=4.5, strength=0.15)
samples_repulsive = GradientDescentSampler(step_size=0.01)(
    interaction_model, x_seed, n_steps=200
)

panels = [
    ("data", data.numpy(), "#9aa0aa"),
    ("implicit + ODE", samples_ode.numpy(), "#C7FF00"),
    ("implicit + gradient descent", samples_gd.numpy(), "#00C7A6"),
    ("diverse (repulsion W)", samples_repulsive.numpy(), "#e11212"),
]
fig, axes = plt.subplots(1, 4, figsize=(15, 4), dpi=130)
for ax, (title, pts, color) in zip(axes, panels):
    ax.scatter(data.numpy()[:, 0], data.numpy()[:, 1], s=4, c="#dfe3e8", alpha=0.35)
    ax.scatter(pts[:, 0], pts[:, 1], s=6, c=color, alpha=0.6)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

fig.tight_layout()
out = Path(__file__).parent / "assets" / "output.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight")
print(f"wrote {out}")
