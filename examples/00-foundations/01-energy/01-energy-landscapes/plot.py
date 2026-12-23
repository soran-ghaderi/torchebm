"""Optional visualization for energy-landscapes (needs: pip install matplotlib).

Renders each energy as a filled contour with its force field -grad E overlaid.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from torchebm.core import GaussianModel, DoubleWellModel, RosenbrockModel
from torchebm.datasets import GridDataset

models = {
    "Gaussian": GaussianModel(
        mean=torch.zeros(2), cov=torch.eye(2), prediction_type=("energy", "score")
    ),
    "Double well": DoubleWellModel(
        barrier_height=2.0, prediction_type=("energy", "score")
    ),
    "Rosenbrock": RosenbrockModel(prediction_type=("energy", "score")),
}

grid = GridDataset(n_samples_per_dim=200, range_limit=3.0, noise=0.0)
gx, gy = grid.meshgrid()
qgrid = GridDataset(n_samples_per_dim=16, range_limit=3.0, noise=0.0).get_data()

fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=130)
for ax, (name, model) in zip(axes, models.items()):
    energy, _ = model(grid.get_data())
    energy = torch.log1p(energy - energy.min()).reshape(200, 200)
    _, score = model(qgrid)
    ax.contourf(gx, gy, energy, levels=40, cmap="magma")
    ax.quiver(qgrid[:, 0], qgrid[:, 1], score[:, 0], score[:, 1],
              color="white", alpha=0.6, width=0.004)
    ax.set_title(name)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

fig.tight_layout()
out = Path(__file__).parent / "assets" / "output.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight")
print(f"wrote {out}")
