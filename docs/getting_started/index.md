---
title: Getting Started
description: Train a generative model on Two Moons and generate new samples from noise with TorchEBM.
icon: material/rocket-launch-outline
---

# Getting Started

Train a neural network on [Two Moons](../examples/00-foundations/02-datasets/index.md)
and generate new points from random noise. Start with flow matching, then
try a different objective on the same dataset.

## Installation

```bash
pip install torchebm
```

The only dependency is PyTorch (`torch>=2.10`). A CUDA-enabled PyTorch build
is optional. The training and sampling code runs on CPU.

## Train a generative flow

The data form two curved bands. The network learns how to move a point at
time `t` from Gaussian noise toward those bands. At training time,
`LinearInterpolant` gives us a point on a straight line from noise to data
and the velocity along that line.

```python title="train_flow.py"
import torch
from torchebm.datasets import TwoMoonsDataset
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import FlowMatchingLoss
from torchebm.models import MLP
from torchebm.samplers import FlowSampler

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
data = TwoMoonsDataset(n_samples=4000, noise=0.05, seed=0, device=device)
model = MLP(in_dim=2, hidden_dim=64, depth=2).to(device)
path = LinearInterpolant()
loss_fn = FlowMatchingLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(3000):
    x1 = data.get_batch(256)
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), device=device)
    x_t, u_t = path(x0, x1, t)
    loss = loss_fn(model(x_t, t), u_t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## Generate new samples

Continue in the same script. `FlowSampler` follows the learned velocity
from fresh noise. It only needs the trained model to generate new points.

```python
model.eval()
noise = torch.randn(2000, 2, device=device)
samples = FlowSampler(integrator="heun")(model, noise, n_steps=50)

# Compare how far noise and generated points are from the nearest training point.
for name, points in [("noise", noise), ("samples", samples)]:
    distance = data.nearest_distances(points)
    print(name, distance.median().item())
```

On a CUDA run with the seed above, the median distance fell from **0.315**
for noise to **0.012** for generated points. Plot the samples to check that
the model covers both moons.

??? example "Plot the data and generated samples with Matplotlib"

    ```python
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharex=True, sharey=True)
    for ax, points, title in zip(axes, [noise, samples, data.get_data()], ["Noise", "Generated", "Data"]):
        ax.scatter(*points.detach().cpu().T, s=1, alpha=0.5)
        ax.set(title=title, aspect="equal")
    plt.show()
    ```

## Train an energy from data

Set `prediction_type="energy"` to predict one scalar per point. The Langevin
sampler differentiates the energy to draw negative samples. Contrastive
divergence lowers the energy of training points and raises it for the negatives.

```python
import torch
from torchebm.datasets import TwoMoonsDataset
from torchebm.losses import ContrastiveDivergenceLoss
from torchebm.models import MLP
from torchebm.samplers import LangevinDynamics

device = "cuda" if torch.cuda.is_available() else "cpu"
data = TwoMoonsDataset(n_samples=3000, noise=0.05, seed=0, device=device)
model = MLP(in_dim=2, hidden_dim=128, depth=2, conditioning=None, prediction_type="energy").to(device)
sampler = LangevinDynamics(step_size=0.1, noise_scale=1.0)
loss_fn = ContrastiveDivergenceLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(1000):
    batch = data.get_batch(256)
    negatives = sampler(model, batch, n_steps=10)
    loss = loss_fn(model(batch), model(negatives))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## Where to go next

- [Compare network architectures](../examples/20-training/06-flow-matching/01-flow-matching-2d.md) for flow matching.
- [Generate in one or a few steps](../examples/20-training/07-flow-maps/02-meanflow-2d.md) with MeanFlow.
- [Train with denoising score matching](../examples/20-training/02-score-matching/01-denoising-score-matching.md) on noisy data.
- [Explore training objectives](../concepts/training.md) or look up a component in the [API reference](../api/index.md).
