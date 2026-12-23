# Getting Started

Flow matching and contrastive divergence on [Two Moons](<https://soran-ghaderi.github.io/torchebm/latest/examples/00-foundations/02-datasets/index.md>).

## Installation

Terminal

```bash
pip install torchebm
```

Requires PyTorch 2.10 or newer. CUDA is optional.

## Train a generative flow

`LinearInterpolant` returns a point between noise and data and its velocity. The training target is `x1 - x0`.

train\_flow.py

```python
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

`FlowSampler` integrates the learned velocity from fresh Gaussian noise.

Python

```python
model.eval()
noise = torch.randn(2000, 2, device=device)
samples = FlowSampler(integrator="heun")(model, noise, n_steps=50)

# Compare how far noise and generated points are from the nearest training point.
for name, points in [("noise", noise), ("samples", samples)]:
    distance = data.nearest_distances(points)
    print(name, distance.median().item())
```

In one CUDA run, the median distance fell from **0.315** to **0.012**. Samples on just one moon can also score well. Plot both to check coverage.

> [!NOTE]
>
> **Plot the data and generated samples with Matplotlib**
>
> Python
>
> ```python
> import matplotlib.pyplot as plt
>
> fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharex=True, sharey=True)
> for ax, points, title in zip(axes, [noise, samples, data.get_data()], ["Noise", "Generated", "Data"]):
>     ax.scatter(*points.detach().cpu().T, s=1, alpha=0.5)
>     ax.set(title=title, aspect="equal")
> plt.show()
> ```

## Train an energy from data

`prediction_type="energy"` returns one scalar per point. Each negative sample starts at a training point and takes ten Langevin steps.

Python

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

[Training examples](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/index.md>) · [Objectives](<https://soran-ghaderi.github.io/torchebm/latest/concepts/training/index.md>) · [API reference](<https://soran-ghaderi.github.io/torchebm/latest/api/index.md>)
