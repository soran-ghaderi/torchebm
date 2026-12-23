r"""Compute scores by differentiating a scalar energy.

For a ring of radius 2, the score should vanish at `(2, 0)` and point
inwards at `(3, 0)`. The script computes the score from a custom
`BaseModel` and shows how to do the same for an MLP.
"""

import torch

from torchebm.core import BaseModel, GaussianModel
from torchebm.models import MLP, energy_gradient


class RingEnergy(BaseModel):
    def __init__(self, radius=2.0, width=0.25, **kwargs):
        super().__init__(**kwargs)
        self.radius, self.width = radius, width

    def forward(self, x):
        return (x.norm(dim=-1) - self.radius) ** 2 / (2 * self.width**2)


points = torch.tensor([[2.0, 0.0], [0.0, 0.0], [3.0, 0.0]])

network = MLP(in_dim=2, hidden_dim=64, depth=1, conditioning=None, prediction_type="energy")
energy = network(points.requires_grad_())
score = -energy_gradient(energy, points)

ring = RingEnergy(prediction_type=("energy", "score"))
gaussian = GaussianModel(mean=torch.zeros(2), cov=torch.eye(2), prediction_type=("energy", "score"))
for name, (energy, score) in {
    "mlp (untrained)": (energy, score),
    "ring": ring(points),
    "gaussian": gaussian(points),
}.items():
    print(f"{name:16s} E = {[round(e, 2) for e in energy.tolist()]}"
          f"   |score| = {[round(s, 2) for s in score.norm(dim=1).tolist()]}")
