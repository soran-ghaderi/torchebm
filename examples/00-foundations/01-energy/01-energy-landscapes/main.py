r"""Evaluate energy and score together.

The same grid is evaluated under Gaussian, double-well and Rosenbrock energies.
The score is the negative gradient of the energy, so a large score marks
a steep slope, even where the energy itself is small.
"""

import torch

from torchebm.core import GaussianModel, DoubleWellModel, RosenbrockModel
from torchebm.datasets import GridDataset

models = {
    "gaussian": GaussianModel(
        mean=torch.zeros(2), cov=torch.eye(2), prediction_type=("energy", "score")
    ),
    "double_well": DoubleWellModel(
        barrier_height=2.0, prediction_type=("energy", "score")
    ),
    "rosenbrock": RosenbrockModel(prediction_type=("energy", "score")),
}

grid = GridDataset(n_samples_per_dim=25, range_limit=3.0, noise=0.0).get_data()

for name, model in models.items():
    energy, score = model(grid)
    print(f"{name:12s} E in [{energy.min():.2f}, {energy.max():.2f}]   "
          f"mean |score| = {score.norm(dim=1).mean():.2f}")
