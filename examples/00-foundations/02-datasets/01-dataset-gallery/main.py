"""Synthetic 2D benchmarks: the standard toy targets used across flow and EBM papers.

Each dataset stores points on construction. Use get_data() for the full
tensor or get_batch(n) to sample stored rows. CheckerboardDataset and
GaussianMixtureDataset also support sample(n) for fresh draws.
"""

import torch

from torchebm.datasets import (
    CheckerboardDataset,
    CircleDataset,
    EightGaussiansDataset,
    GaussianMixtureDataset,
    GridDataset,
    PinwheelDataset,
    SwissRollDataset,
    TwoMoonsDataset,
)

N, SEED = 2048, 0

datasets = {
    "gaussian_mixture": GaussianMixtureDataset(n_samples=N, seed=SEED),
    "eight_gaussians": EightGaussiansDataset(n_samples=N, seed=SEED),
    "two_moons": TwoMoonsDataset(n_samples=N, noise=0.05, seed=SEED),
    "swiss_roll": SwissRollDataset(n_samples=N, seed=SEED),
    "circle": CircleDataset(n_samples=N, seed=SEED),
    "checkerboard": CheckerboardDataset(n_samples=N, seed=SEED),
    "pinwheel": PinwheelDataset(n_samples=N, seed=SEED),
    "grid": GridDataset(n_samples_per_dim=45, seed=SEED),
}

for name, dataset in datasets.items():
    x = dataset.get_data()
    extent = x.abs().max().item()
    print(f"{name:17s} shape {tuple(x.shape)}   mean {x.mean(0).round(decimals=2).tolist()}"
          f"   std {x.std(0).round(decimals=2).tolist()}   extent {extent:.2f}")

print("len(two_moons) =", len(datasets["two_moons"]))
