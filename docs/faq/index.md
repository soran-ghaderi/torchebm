---
title: Frequently Asked Questions
description: Common questions about TorchEBM's scope, components, and usage.
icon: material/help-circle-outline
---

# Frequently Asked Questions

## What is TorchEBM?

TorchEBM is a PyTorch library of composable primitives for generative models
built from fields on data space: energies and vector fields, samplers, losses,
interpolants, couplings, integrators, and schedulers. It covers EBMs,
diffusion, flow matching, equilibrium, mixed-field and energy matching, flow
maps, and one-step generators; Schrödinger bridges and discrete or manifold
data spaces are on the roadmap. See [Concepts](../concepts/index.md).

## Which kinds of models does TorchEBM support?

Scalar fields, vector fields and one-step generators. An energy-based model is
a scalar field, an energy, sampled through its gradient. Flow-matching
velocities, diffusion scores and the implicit equilibrium-matching field are
vector fields, and one-step generators map noise to data.
[Concepts](../concepts/index.md#fields-and-processes) places every kind of
model.

## How does it relate to diffusers, torchdiffeq, or POT?

`diffusers` provides production diffusion pipelines around pretrained
checkpoints; TorchEBM provides the mathematical components those methods are
made of, for research on the methods themselves. `torchdiffeq` provides general ODE
solvers; TorchEBM implements its own integrator layer (fixed-step, adaptive,
implicit, symplectic) shared by MCMC and flow sampling, with no external
solver dependency. `POT` is a general OT library; TorchEBM likewise implements
its own coupling layer, the pairing rules its transport-based objectives
consume, shared across the library with no external OT dependency.

## Which training objective should I use?

[Training](../concepts/training.md) compares the
training regimes and lists every loss in a table generated from the package;
each loss's docstring gives its paper. In brief: contrastive divergence fits an energy by approximate
maximum likelihood with MCMC inside the loss; denoising score matching trains
an energy without sampling; flow matching regresses a time-conditioned
velocity; equilibrium matching trains a time-invariant field or energy,
sampled by ODE integration or fixed-point iteration; mixed-field matching
trains one field for transport up to a threshold and refinement above it;
energy matching trains one time-invariant energy for both transport and
Boltzmann sampling; flow-map losses (shortcut models, MeanFlow) and the
drifting and W-Flow losses train models that generate in one or a few model
calls.

## How do samplers and integrators compose?

Samplers that integrate dynamics accept `integrator=` as a registry name or
instance: `LangevinDynamics` and HMC use it for their dynamics, `FlowSampler`
for ODE/SDE generation, and `MixedFieldSampler` for its transport phase.
`get_integrator("rk4")` constructs one directly. See the
[sampling examples](../examples/10-sampling/index.md).

## Why do I see deprecation warnings? { #why-do-i-see-deprecation-warnings-about-model-bound-losses-and-samplers }

For the MLP rename, import `MLP` from `torchebm.models`. The previous name
`TimeConditionedMLP` is an alias for the same class. Existing constructor
arguments and weights still work. Use `conditioning=None` for a plain MLP.

For pairwise repulsion during sampling, import `RepulsiveInteraction` from
`torchebm.models`. The old name `InteractionModel` is a deprecated alias.

TorchEBM moved to the standard PyTorch loop: losses take model outputs and
samplers take the model at call time. The old forms keep working and warn
once per process until their removal release:

<!-- torchebm:table deprecations -->

`tests/test_deprecations.py` enforces the removal window. The scripts in
`examples/20-training` show each loop in full.

## How do I define a custom energy?

Subclass `BaseModel` with any differentiable `forward` mapping `(N, d)` to
`(N,)`; built with `prediction_type="score"` or `("energy", "score")`, the
call returns the autograd score. See [Models](../concepts/index.md#models)
and the [foundations examples](../examples/00-foundations/index.md).

## Do I need a GPU?

No. Every example and test runs on CPU; the library is device-agnostic and
components accept a `device=` argument. A GPU matters for training neural
energies and for large chain counts.

## Why do my Langevin samples diverge or collapse?

The usual causes are a step size too large for the energy's curvature
(diverges) or a noise scale of zero (collapses to a mode; that is gradient
descent). Anneal the step size with a scheduler, as in
[Call conventions](../concepts/sampling.md#call-conventions).

## How are the examples kept correct?

Every example outside the sampling demos is executed by CI as a smoke test
(`pytest -m examples tests/examples`) with `TORCHEBM_SMOKE=1` shrinking
iteration counts. If an API change breaks an example, the build fails.

## Where do benchmarks live?

On the external dashboard at
[soran-ghaderi.github.io/torchebm-benchmarks](https://soran-ghaderi.github.io/torchebm-benchmarks/),
generated from `benchmarks/` runs in this repository. The
[performance guide](../developer_guide/performance.md) describes the workflow.

## What is on the roadmap?

Schrödinger bridges, and discrete and manifold data spaces. Bridge matching
needs a probability path with a latent term \(\gamma(t) z\) and an SDE sampler
that consumes a learned velocity and score together; iterative proportional
fitting runs simulation inside the training loop. Both build on the couplings
(including entropic OT) and the SDE integrators in the library.
[Concepts](../concepts/index.md#design-choices) lists the roadmap.

## How do I cite TorchEBM?

Use the BibTeX entry on the [home page](../index.md#citation). GitHub also
serves it from `CITATION.cff` through the "Cite this repository" button, which
exports BibTeX and APA.

## How do I contribute?

Start with the [Developer Guide](../developer_guide/index.md): environment setup,
code guidelines, and the PR workflow. Adding an example is a good first
contribution; the steps are in the
[examples overview](../examples/index.md).

Questions not covered here:
[open an issue](https://github.com/soran-ghaderi/torchebm/issues).
