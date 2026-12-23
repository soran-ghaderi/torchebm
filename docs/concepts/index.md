---
title: Concepts
description: Energy-based and transport-based formulations of generative models.
icon: material/lightbulb-outline
---

# Concepts

[Training objectives](training.md) · [Sampling methods](sampling.md)

An energy specifies which outcomes are more likely. A transport specifies how
to generate them. Both can describe the same distribution \(p_\theta\).

## Energy-based formulation

A scalar energy \(E_\theta\) determines the density up to a normalizing
constant \(Z_\theta = \int e^{-E_\theta(u)}\,du\).

\[
p_\theta(x) = \frac{e^{-E_\theta(x)}}{Z_\theta}.
\]

The normalizer drops out of the score, so a sampler can use the energy gradient directly.

\[
\nabla_x \log p_\theta(x) = -\nabla_x E_\theta(x).
\]

## Transport-based formulation

Draw \(Z \sim p_0\) from a source distribution. A transition kernel
\(K_\theta(z,\cdot)\) gives the output distribution for each input \(z\).
Averaging over inputs gives the model distribution.

\[
p_\theta(dx) = \int K_\theta(z,dx)\,p_0(dz).
\]

For deterministic transport, each input maps to a single output \(T_\theta(z)\).
The model distribution is the **pushforward** of \(p_0\).

\[
p_\theta = (T_\theta)_\# p_0.
\]

**Continuous time.** Integrate from \(X_0=Z\) to \(X_1\). The drift \(b_\theta\)
sets the direction of motion and \(\sigma_t\) scales the Brownian noise.
Setting \(\sigma_t=0\) gives a deterministic flow.

\[
dX_t = b_\theta(X_t,t)\,dt + \sigma_t\,dW_t.
\]

**Discrete time.** Compose \(N\) transition kernels starting from \(X_0=Z\).
For deterministic steps, this amounts to composing maps.

\[
X_{k+1} = T_{\theta,k}(X_k), \quad 0 \le k < N.
\]

**Direct transport.** A one-step generator learns the full transport map
and evaluates it once per sample.

\[
X = T_\theta(Z), \quad Z \sim p_0.
\]

---

## Models

The same `MLP` can predict a vector field or a scalar energy.
`prediction_type="energy"` returns one value per sample, shape `(N,)`.
Setting `out_dim=1` on a vector model keeps the feature axis, shape `(N, 1)`.

```python
import torch
from torchebm.models import MLP, energy_gradient

model = MLP(in_dim=2, conditioning=None, prediction_type="energy")
x = torch.randn(64, 2, requires_grad=True)
energy = model(x)
score = -energy_gradient(energy, x, create_graph=True)
```

Use `create_graph=True` to train through the score. Samplers that consume
scores differentiate scalar energies automatically. A network with
`prediction_type="score"` predicts the score directly.

For [custom energies](../examples/00-foundations/01-energy/02-custom-energy.md),
`BaseModel` can return the energy, its score or both in one call. For image-scale
conditional models, `torchebm.models` provides `DiT` (size presets `dit_s_2`
through `dit_xl_8`) and its components.

## Design choices

*Italics* mark planned support.

| Choice | Options |
| --- | --- |
| Data space | Euclidean, *manifolds*, *discrete states* |
| Representation | Energy, velocity, score, noise prediction, flow map, generator, *jump rates* |
| Time inputs | None, one time \(t\), two times \(s,t\) |
| Dynamics | ODE, SDE, *jump process* |
| Endpoints | [Couplings](training.md#couplings) between source and data, *stochastic bridges with prescribed marginals* |
| Training | Likelihood gradients, regression, self-consistency |
| Generation | MCMC, numerical integration, fixed-point iteration, flow-map steps, direct generation |

## Components

Each package lists its imports. ↑ marks an import from the same row or above.

<!-- torchebm:diagram components -->
