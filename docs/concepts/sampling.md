---
title: Sampling
description: From MCMC on a fixed energy to ODE/SDE integration of learned fields, and the integrators they share.
icon: material/chart-scatter-plot
---

# Sampling

A sampler takes a model and initial states and returns samples. Samplers that
integrate dynamics share the integrators in `torchebm.integrators`:

<!-- torchebm:table samplers -->

## MCMC on an energy

**Langevin dynamics** follows the score \(-\nabla_x E\) with added Gaussian
noise,

\[
x_{k+1} = x_k - \eta\, \nabla_x E(x_k) + \sqrt{2\eta}\; \varepsilon_k,
\qquad \varepsilon_k \sim \mathcal{N}(0, I),
\]

and generates the negatives of contrastive divergence and the samples of
annealed generation:

```python
from torchebm.samplers import LangevinDynamics
sampler = LangevinDynamics(step_size=0.02, noise_scale=1.0)
samples = sampler(model, torch.randn(2000, 2), n_steps=500)
```

**Hamiltonian Monte Carlo** adds a momentum variable, integrates Hamiltonian
dynamics with the leapfrog integrator and applies a Metropolis accept/reject
step. **Riemannian manifold HMC** replaces the constant mass matrix with a
position-dependent metric and integrates the resulting non-separable
Hamiltonian with the generalised (implicit) leapfrog integrator.

```python
from torchebm.samplers import HamiltonianMonteCarlo
sampler = HamiltonianMonteCarlo(step_size=0.1, n_leapfrog_steps=10)
samples = sampler(model, torch.randn(1000, 2), n_steps=300)
```

## Gradient descent and fixed-point iteration

`GradientDescentSampler` and `NesterovSampler` add no noise. On an energy they
descend to its minima, \(x \leftarrow x - \eta \nabla_x E(x)\). On a
non-conservative field \(f\), such as an implicit equilibrium-matching model
(`prediction_type="velocity"`), the update \(x \leftarrow x + \eta f(x)\) is a
fixed-point iteration toward the stable zeros (attractors) of \(f\). It is the
explicit Euler step of the autonomous ODE \(\dot x = f(x)\), so `FlowSampler`
and `GradientDescentSampler` apply the same update to such a field over
different time intervals.

## Call conventions

All samplers share four conventions:

- **The model is an argument of the call**, `sampler(model, x, n_steps=...)`,
  as in `torchdiffeq`, so one sampler works with analytic energies, trained
  energies and score models (see [Models](index.md#models)).
- **Chains are the batch dimension.** The rows of `x` are updated in one
  batched operation, so the number of chains is the batch size.
- **Trajectories are tensors.** `return_trajectory=True` returns the state
  after every step, shape `(batch, n_steps, ...)`.
- **Hyperparameters can be scheduled.** A `Schedulable` parameter (a step
  size, a noise scale, a temperature in a loss) accepts a float or a
  `BaseScheduler`, and the component that uses it advances it once per step.
  Annealed Langevin is a scheduled step size or noise scale. A `Schedulable`
  model such as `InteractionModel` is advanced with the sampler.

```python
from torchebm.core import CosineScheduler
from torchebm.samplers import LangevinDynamics

sampler = LangevinDynamics(
    step_size=CosineScheduler(start_value=0.05, end_value=0.005, n_steps=500),
)
samples = sampler(model, torch.randn(2000, 2), n_steps=500)
```

## Continuous-time generation

`FlowSampler` integrates a learned field from noise to data:

```python
from torchebm.samplers import FlowSampler
sampler = FlowSampler(interpolant="linear", prediction_type="velocity",
                      integrator="heun")
samples = sampler(model, torch.randn(4096, 2), n_steps=50)
```

`prediction_type` names the network output (`"velocity"`, `"score"` or
`"epsilon"`), and the interpolant converts it (see
[Interpolants](training.md#interpolants)). `mode="ode"` (default) integrates
the probability-flow ODE; `mode="sde"` adds a diffusion term whose form is set
by `diffusion_form=` and `last_step=`. The call also accepts a custom time
grid, `t=`, in place of `n_steps`. With a fixed-step integrator it supports
`return_trajectory`; adaptive integrators (`dopri5`, ...) return the final
state only. A time-invariant equilibrium-matching model is integrated as a
velocity, the default `prediction_type`.

`MixedFieldSampler` integrates a mixed-field model up to the threshold \(a\)
and then iterates its refinement field; `FlowMapSampler` composes one or a few
steps of a flow map.

## Integrators

`torchebm.integrators` provides explicit Runge-Kutta schemes (e.g. `heun`,
`rk4`), adaptive step-size solvers (e.g. `dopri5`), implicit schemes for stiff
dynamics, and symplectic integrators for Hamiltonian dynamics (e.g.
`leapfrog`):

<!-- torchebm:table integrators -->

Samplers that integrate dynamics accept `integrator=` as a registry name or an
instance, and `get_integrator` builds one directly:

```python
from torchebm.integrators import get_integrator
integrator = get_integrator("rk4")
```

Examples: [Sampling](../examples/10-sampling/index.md).
