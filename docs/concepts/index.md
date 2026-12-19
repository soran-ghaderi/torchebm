---
title: Concepts
description: The design behind TorchEBM, fields on data space and the processes samplers build from them, the design choices of each method, and the components.
icon: material/lightbulb-outline
---

# Concepts

The model is a scalar or vector field on data space, optionally
time-conditioned. A sampler turns it into a process (an ODE, an SDE or an MCMC
chain) that generates samples from the data distribution.
[Training](training.md) covers the objectives, interpolants and couplings;
[Sampling](sampling.md) covers the samplers and integrators.

## Fields and processes

The process a sampler builds from a field is a Markov process on data
space[^gm]. A model in TorchEBM is one of three kinds.

**An energy (a scalar field).** An energy \(E_\theta\) defines the density

\[
p_\theta(x) = \frac{e^{-E_\theta(x)}}{Z_\theta},
\qquad Z_\theta = \int e^{-E_\theta(x)}\,dx ,
\]

and the drift \(-\nabla_x E_\theta\). Langevin and Hamiltonian dynamics sample
\(p_\theta\) from the gradient alone, so \(Z_\theta\) is never computed, and
score matching fits the score \(s_\theta(x) = -\nabla_x E_\theta(x)\)
directly[^hyvarinen][^vincent]. The gradient of an energy is a conservative
(curl-free) field.

**A vector field.** The network outputs the drift directly: a velocity, a
score, or a noise prediction, optionally conditioned on time. On a probability
path the three determine one another through affine
relations[^albergo][^song-sde] (see
[Interpolants](training.md#interpolants)). A vector field is the gradient of an
energy only if it is conservative, and a field fitted by regression can be
non-conservative. For a Gaussian source paired independently with the data,
the exact marginal velocity is the gradient of a time-dependent potential; for
other sources and couplings it can be non-conservative. The time-invariant
field of implicit equilibrium matching is non-conservative in general, even at
its optimum, because its target averages noise levels with weights that
depend on \(x\).

**A one-step generator.** A network \(x = f_\theta(\epsilon)\) maps noise to
data in one call. Its losses regress generated samples onto stop-gradient
targets computed from a field: the drifting field, or the velocity of a
Wasserstein gradient flow.

## Models

Any differentiable map from a batch `(N, d)` to energies `(N,)` is a valid
model. `forward` returns the energy; the call returns what `prediction_type`
names: the energy (default), the score \(-\nabla_x E\) through autograd, or
both from one pass. `BaseModel` adds device and dtype handling:

```python
import torch
from torch import nn
from torchebm.core import BaseModel

class MLP(BaseModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.net = nn.Sequential(
            nn.Linear(2, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

model = MLP(prediction_type=("energy", "score"))
energy, score = model(torch.randn(64, 2))
```

A model declares the output its loss takes; samplers read `prediction_type`
and differentiate an energy into the score themselves. For image-scale
conditional models, `torchebm.models` provides `DiT` (size presets `dit_s_2`
through `dit_xl_8`) and its components.

## Design choices

Each method takes one option in each row. Options in *italics* are on the
roadmap; the rest are supported.

| Choice | Options |
| --- | --- |
| Data space | Euclidean \(\mathbb{R}^d\); *manifolds*; *discrete states* |
| Representation | energy; vector field (velocity, score, noise); two-time flow map \(F(x, s, t)\) or average velocity \(u(x, s, t)\); one-step generator \(x = f(\epsilon)\); *jump rates* |
| Time | time-invariant \(f(x)\); time-conditioned \(f(x, t)\); two times \(f(x, s, t)\) |
| Noise | deterministic (ODE); diffusion (SDE); *jumps* |
| Endpoints | any source that can be sampled (Gaussian noise, another dataset), paired with the data by a coupling |
| Training | regression along a path; MCMC in the loss; self-consistency; regression of generated samples onto targets computed from a field; *iterative proportional fitting* |
| Generation | integration over a fixed time interval (ODE or SDE); iteration toward attractors or a stationary distribution (MCMC, fixed-point iteration); one or a few flow-map steps; one generator call |

A flow map gives the solution of an ODE over a finite interval[^fmm]; as the
interval goes to zero it gives the vector field, \(u(x, t, t) = f(x, t)\).
For a Brownian reference, the optimal Schrödinger-bridge drift[^debortoli] is
\(\sigma^2 \nabla_x \log \varphi_t\), the gradient of a time-dependent
potential; as the reference noise goes to zero, the bridge reduces to dynamic
optimal transport, which flow matching with an OT coupling approximates.
Schrödinger bridges are on the roadmap: they need a probability path with a
latent term \(\gamma(t) z\) and an SDE sampler that uses a learned velocity and
score together. Discrete and manifold data spaces need their own paths, models
and samplers.

## Components

The design choices map onto subpackages: the representation and the time are
the model (`core`, `models`), the endpoints are the interpolant and the
coupling (`interpolants`, `couplings`), the training is the loss (`losses`),
and the noise and the generation are the sampler and its integrator
(`samplers`, `integrators`). Each box below is a subpackage and lists the
subpackages it imports at run time; every import points to a lower row except
those marked ↑. The diagram is generated from the package's imports at build
time, without deprecated classes:

<!-- torchebm:diagram components -->

[^gm]: P. Holderrieth, M. Havasi, J. Yim, N. Shaul, I. Gat, T. Jaakkola, B. Karrer, R. T. Q. Chen, and Y. Lipman. Generator matching: generative modeling with arbitrary Markov processes. *ICLR*, 2025.
[^hyvarinen]: A. Hyvärinen. Estimation of non-normalized statistical models by score matching. *JMLR*, 6, 2005.
[^vincent]: P. Vincent. A connection between score matching and denoising autoencoders. *Neural Computation*, 23(7), 2011.
[^song-sde]: Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, and B. Poole. Score-based generative modeling through stochastic differential equations. *ICLR*, 2021.
[^albergo]: M. S. Albergo, N. M. Boffi, and E. Vanden-Eijnden. Stochastic interpolants: a unifying framework for flows and diffusions. arXiv:2303.08797, 2023.
[^debortoli]: V. De Bortoli, J. Thornton, J. Heng, and A. Doucet. Diffusion Schrödinger bridge with applications to score-based generative modeling. *NeurIPS*, 2021.
[^fmm]: N. M. Boffi, M. S. Albergo, and E. Vanden-Eijnden. Flow map matching. arXiv:2406.07507, 2024.
