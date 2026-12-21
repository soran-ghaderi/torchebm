---
title: Training
description: Contrastive divergence, score matching and the simulation-free transport objectives, and the interpolants and couplings that build their targets.
icon: material/target
---

# Training

The losses in `torchebm.losses` differ mainly in whether a sampler runs inside
the loss. Contrastive divergence runs MCMC at every update (simulation-based);
score matching and the transport objectives (flow, equilibrium, mixed-field
and energy matching) fit the model by regression, with no sampler in the loss
(simulation-free). Each loss's docstring gives its equation, its paper and a
training step in the paper's setup:

<!-- torchebm:table losses -->

## Contrastive divergence

For an energy \(E_\theta\) with \(p_\theta(x) \propto e^{-E_\theta(x)}\),
maximum likelihood gives the gradient

\[
\nabla_\theta \, \mathbb{E}_{x \sim p_{\text{data}}}[-\log p_\theta(x)]
= \mathbb{E}_{x \sim p_{\text{data}}}[\nabla_\theta E_\theta(x)]
- \mathbb{E}_{x \sim p_\theta}[\nabla_\theta E_\theta(x)] .
\]

The first term lowers the energy of data and the second raises the energy of
model samples. CD-k estimates the second term with k steps of MCMC started at
the data[^hinton]:

```python
from torchebm.losses import ContrastiveDivergenceLoss
from torchebm.samplers import LangevinDynamics

loss_fn = ContrastiveDivergenceLoss()
sampler = LangevinDynamics(step_size=0.1)
negatives = sampler(model, batch, n_steps=10)
loss = loss_fn(model(batch), model(negatives))
```

Starting the chains from a `ReplayBuffer` instead (`sampler(model,
buffer.sample(n), n_steps=10)`, then `buffer.add(negatives)`) gives persistent
CD: chains continue across updates, so each chain runs for more than k steps
in total.

## Score matching

Score matching fits the score \(-\nabla_x E_\theta\) and needs no model
samples[^hyvarinen]. The exact objective needs the Hessian trace. Denoising
score matching[^vincent] fits the score on noisy data. Here the network
outputs an energy and the loss trains through its input gradient.

```python
from torchebm.losses import DenoisingScoreMatchingLoss
from torchebm.models import MLP, energy_gradient

model = MLP(in_dim=2, conditioning=None, prediction_type="energy")
noise = torch.randn_like(batch)
noisy = (batch + 0.1 * noise).requires_grad_()
score = -energy_gradient(model(noisy), noisy, create_graph=True)
loss = DenoisingScoreMatchingLoss()(score, -noise / 0.1)
```

Sliced score matching estimates the trace with random projections. DSM
over several noise levels is the training objective of score-based generative
models[^song-ermon].

## Flow, equilibrium, mixed-field and energy matching

These objectives regress the model onto targets built from an interpolant
path (see [Interpolants and couplings](#interpolants-and-couplings)).

**Flow matching** regresses a time-conditioned velocity field `v(x, t)` onto
the path velocity `u_t`; `FlowSampler` integrates it from noise to data. A
coupling pairs noise with data, `compute_density_for_timestep_sampling` draws
`t` from a non-uniform density, and `weight=` reweights the loss per sample.

```python
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import FlowMatchingLoss
from torchebm.samplers import FlowSampler

path, loss_fn = LinearInterpolant(), FlowMatchingLoss()
x_t, u_t = path(torch.randn_like(x1), x1, t)
loss = loss_fn(model(x_t, t), u_t)
samples = FlowSampler()(model, torch.randn(64, 2), n_steps=50)
```

**Equilibrium matching** trains a time-invariant model toward `c(t) u_t`, the
path velocity scaled by `c(t)`, the truncated decay of the paper, which is
zero at the data. With the implicit formulation the model is a time-invariant
velocity field (a model that declares `prediction_type="velocity"`, such as
`DiT`, needs the same on the gradient samplers). With the explicit formulation
(EqM-E), the network predicts a scalar energy and its negative input gradient
gives the field. Samples come from `FlowSampler` or from
[fixed-point iteration](sampling.md#gradient-descent-and-fixed-point-iteration)
with `GradientDescentSampler`:

```python
from torchebm.losses import EquilibriumMatchingLoss
from torchebm.samplers import FlowSampler, GradientDescentSampler

x_t, u_t = path(torch.randn_like(x1), x1, t)
loss = EquilibriumMatchingLoss()(model(x_t), u_t, t)
samples_ode = FlowSampler(integrator="euler")(model, x0, n_steps=100)
samples_gd = GradientDescentSampler(step_size=0.05)(model, x0, n_steps=200)
```

**Mixed-field matching** uses the time input up to a threshold \(a\) and holds
it at \(a\) above (the model is built with `max_time=a`), so one network is a
transport field far from the data and a time-invariant refinement field near
it. An optional endpoint penalty on clean examples (rows with \(t = 1\)) keeps
refined samples at the data. `MixedFieldSampler` samples from it.

**Energy matching** (arXiv:2504.10612) trains a single time-invariant energy
in two phases: OT flow matching on its score, then the same loss plus a
contrastive term with temperature-scheduled Langevin negatives.
Use `energy_matching_inputs` to compute the
score and path velocity. For joint training, pass both Langevin samplers
to add the positive and negative energies. The first sampler starts at
the source and the second at the data.

```python
from torchebm.core import TemperatureScheduler
from torchebm.couplings import SinkhornCoupling
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import EnergyMatchingLoss
from torchebm.models import MLP
from torchebm.samplers import LangevinDynamics
from torchebm.utils import energy_matching_inputs

model = MLP(in_dim=2, conditioning=None, prediction_type="energy")
loss_fn = EnergyMatchingLoss(cd_trim_fraction=0.0, cd_clamp=None)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
coupling = SinkhornCoupling(reg=0.01)
path = LinearInterpolant()
temperature = TemperatureScheduler(epsilon_max=0.15)
sweep = LangevinDynamics(step_size=0.01, noise_scale=temperature)
hold = LangevinDynamics(step_size=0.01, noise_scale=0.15**0.5)

for step, x1 in enumerate(batches):
    pairs = coupling(torch.randn_like(x1), x1)
    inputs = energy_matching_inputs(
        model, *pairs, interpolant=path,
        samplers=(sweep, hold) if step >= 20000 else None,
    )
    loss = loss_fn(*inputs, weight=pairs.weights)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

For diverse sampling, `RepulsiveInteraction` adds pairwise repulsion to
the trained energy.

## Interpolants and couplings

The transport objectives regress the model onto a path between a source and
the data. Two independent choices define the path: the **interpolant** (its
coefficients over time) and the **coupling** (which source point is paired
with which data point). Any interpolant works with any coupling and any loss
that takes pairs.

### Interpolants

An interpolant defines

\[
x_t = \alpha(t)\, x_1 + \sigma(t)\, x_0,
\qquad
u_t = \dot{\alpha}(t)\, x_1 + \dot{\sigma}(t)\, x_0,
\]

with \(x_0 \sim \mathcal{N}(0, I)\) and \(x_1 \sim p_{\text{data}}\); the
conditional velocity \(u_t\) is the regression target of flow matching. For
\(x_0\) independent of \(x_1\), the marginal velocity, score and noise
prediction determine one another through affine
relations[^albergo][^song-sde]. The base class implements them
(`velocity_to_score`, `score_to_velocity`, `velocity_to_noise`) together with
the SDE coefficients (`compute_drift`, `compute_diffusion`), so `FlowSampler`
accepts any prediction type on any path.

<!-- torchebm:table interpolants -->

```python
from torchebm.interpolants import LinearInterpolant
path = LinearInterpolant()
x_t, u_t = path(x0, x1, t)
```

### Couplings

A coupling re-pairs each batch before interpolation. Under an independent
pairing many \((x_0, x_1)\) pairs cross, and the marginal velocity field is
curved. Minibatch OT couplings reduce these crossings, so the marginal flow is
straighter[^tong]; this lowers the variance of the regression target and the
number of integration steps generation needs[^liu]. Reflow[^liu] pairs noise
with the model's own outputs, `x1 = sampler(model, x0, n_steps=50)`.

<!-- torchebm:table couplings -->

```python
from torchebm.couplings import SinkhornCoupling
x0, x1 = SinkhornCoupling(reg=0.05)(x0, x1)
```

A coupling returns a `CouplingResult`, which unpacks as `(x0, x1)` and has
extra outputs as attributes. Unbalanced OT couplings add `weights`, per-pair
weights that losses take through `weight=`. `get_coupling` builds a coupling
from its registry name.

Examples: [Training](../examples/20-training/index.md).

[^hinton]: G. E. Hinton. Training products of experts by minimizing contrastive divergence. *Neural Computation*, 14(8), 2002.
[^hyvarinen]: A. Hyvärinen. Estimation of non-normalized statistical models by score matching. *JMLR*, 6, 2005.
[^vincent]: P. Vincent. A connection between score matching and denoising autoencoders. *Neural Computation*, 23(7), 2011.
[^song-ermon]: Y. Song and S. Ermon. Generative modeling by estimating gradients of the data distribution. *NeurIPS*, 2019.
[^song-sde]: Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, and B. Poole. Score-based generative modeling through stochastic differential equations. *ICLR*, 2021.
[^albergo]: M. S. Albergo, N. M. Boffi, and E. Vanden-Eijnden. Stochastic interpolants: a unifying framework for flows and diffusions. arXiv:2303.08797, 2023.
[^tong]: A. Tong et al. Improving and generalizing flow-based generative models with minibatch optimal transport. *TMLR*, 2024.
[^liu]: X. Liu, C. Gong, and Q. Liu. Flow straight and fast: learning to generate and transfer data with rectified flow. *ICLR*, 2023.
