# Concepts

[Training objectives](<https://soran-ghaderi.github.io/torchebm/latest/concepts/training/index.md>) · [Sampling methods](<https://soran-ghaderi.github.io/torchebm/latest/concepts/sampling/index.md>)

An energy specifies which outcomes are more likely. A transport specifies how to generate them. Both can describe the same distribution \\(p\_\\theta\\).

## Energy-based formulation

A scalar energy \\(E\_\\theta\\) determines the density up to a normalizing constant \\(Z\_\\theta = \\int e^{-E\_\\theta(u)}\\,du\\).

\\\[ p\_\\theta(x) = \\frac{e^{-E\_\\theta(x)}}{Z\_\\theta}. \\\]

The normalizer drops out of the score, so a sampler can use the energy gradient directly.

\\\[ \\nabla\_x \\log p\_\\theta(x) = -\\nabla\_x E\_\\theta(x). \\\]

## Transport-based formulation

Draw \\(Z \\sim p\_0\\) from a source distribution. A transition kernel \\(K\_\\theta(z,\\cdot)\\) gives the output distribution for each input \\(z\\). Averaging over inputs gives the model distribution.

\\\[ p\_\\theta(dx) = \\int K\_\\theta(z,dx)\\,p\_0(dz). \\\]

For deterministic transport, each input maps to a single output \\(T\_\\theta(z)\\). The model distribution is the **pushforward** of \\(p\_0\\).

\\\[ p\_\\theta = (T\_\\theta)\_\\\# p\_0. \\\]

**Continuous time.** Integrate from \\(X\_0=Z\\) to \\(X\_1\\). The drift \\(b\_\\theta\\) sets the direction of motion and \\(\\sigma\_t\\) scales the Brownian noise. Setting \\(\\sigma\_t=0\\) gives a deterministic flow.

\\\[ dX\_t = b\_\\theta(X\_t,t)\\,dt + \\sigma\_t\\,dW\_t. \\\]

**Discrete time.** Compose \\(N\\) transition kernels starting from \\(X\_0=Z\\). For deterministic steps, this amounts to composing maps.

\\\[ X\_{k+1} = T\_{\\theta,k}(X\_k), \\quad 0 \\le k \< N. \\\]

**Direct transport.** A one-step generator learns the full transport map and evaluates it once per sample.

\\\[ X = T\_\\theta(Z), \\quad Z \\sim p\_0. \\\]

---

## Models

The same `MLP` can predict a vector field or a scalar energy. `prediction_type="energy"` returns one value per sample, shape `(N,)`. Setting `out_dim=1` on a vector model keeps the feature axis, shape `(N, 1)`.

Python

```python
import torch
from torchebm.models import MLP, energy_gradient

model = MLP(in_dim=2, conditioning=None, prediction_type="energy")
x = torch.randn(64, 2, requires_grad=True)
energy = model(x)
score = -energy_gradient(energy, x, create_graph=True)
```

Use `create_graph=True` to train through the score. Samplers that consume scores differentiate scalar energies automatically. A network with `prediction_type="score"` predicts the score directly.

For [custom energies](<https://soran-ghaderi.github.io/torchebm/latest/examples/00-foundations/01-energy/02-custom-energy/index.md>), `BaseModel` can return the energy, its score or both in one call. For image-scale conditional models, `torchebm.models` provides `DiT` (size presets `dit_s_2` through `dit_xl_8`) and its components.

## Design choices

*Italics* mark planned support.

| Choice | Options |
| --- | --- |
| Data space | Euclidean, *manifolds*, *discrete states* |
| Representation | Energy, velocity, score, noise prediction, flow map, generator, *jump rates* |
| Time inputs | None, one time \\(t\\), two times \\(s,t\\) |
| Dynamics | ODE, SDE, *jump process* |
| Endpoints | [Couplings](<https://soran-ghaderi.github.io/torchebm/latest/concepts/training/index.md#couplings>) between source and data, *stochastic bridges with prescribed marginals* |
| Training | Likelihood gradients, regression, self-consistency |
| Generation | MCMC, numerical integration, fixed-point iteration, flow-map steps, direct generation |

## Components

Each package lists its imports. ↑ marks an import from the same row or above.

[`losses`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/index.md>)imports `core`, `samplers`, `interpolants`, `couplings`

[`samplers`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/samplers/index.md>)imports `core`, `interpolants`, `integrators`

[`interpolants`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/interpolants/index.md>)imports `core`

[`couplings`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/couplings/index.md>)imports `core`

[`integrators`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/index.md>)imports `core`

[`models`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/models/index.md>)imports `core`, `cuda`

[`core`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/core/index.md>)imports ↑`interpolants`, ↑`couplings`, `utils`

[`datasets`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/datasets/index.md>)

[`utils`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/utils/index.md>)

[`cuda`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/cuda/index.md>)

PyTorch
