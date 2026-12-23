r"""Compare transport costs on a fixed minibatch.

Keep the noise and data batches fixed and change which points are paired.
The mean squared distance measures transport cost. For unbalanced Sinkhorn,
the script also reports the range of pair weights.

In minibatch optimal transport (Tong et al., 2024), the coupling pairs
the samples before interpolation.
"""

import torch

from torchebm.couplings import (
    ExactOTCoupling,
    GreedyCoupling,
    IndependentCoupling,
    SinkhornCoupling,
    UnbalancedSinkhornCoupling,
)
from torchebm.datasets import TwoMoonsDataset

torch.manual_seed(0)
x0 = torch.randn(512, 2)
x1 = TwoMoonsDataset(n_samples=512, noise=0.05, seed=0).get_data()


def cost(a, b):
    return ((b - a) ** 2).sum(-1).mean()


couplings = {
    "independent": IndependentCoupling(),
    "greedy": GreedyCoupling(),
    "sinkhorn (reg=0.05)": SinkhornCoupling(reg=0.05),
    "exact OT": ExactOTCoupling(),
}

print(f"{'coupling':22s} E||x1 - x0||^2")
for name, coupling in couplings.items():
    x0_paired, x1_paired = coupling(x0, x1)
    print(f"{name:22s} {cost(x0_paired, x1_paired):.3f}")

result = UnbalancedSinkhornCoupling(reg=0.05, reg_marginal=1.0)(x0, x1)
weights = result.weights
print(f"unbalanced sinkhorn    {cost(result.x0, result.x1):.3f}"
      f"   weights: min {weights.min():.2f} max {weights.max():.2f} (uniform would be 1.0)")
