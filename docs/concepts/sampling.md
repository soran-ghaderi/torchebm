---
title: Sampling
description: Initial distributions, transition dynamics and numerical integration in TorchEBM.
icon: material/chart-scatter-plot
---

# Sampling

## Initial distributions

Draw initial states \(X_0 \sim p_0\). For transport, use the source
distribution from training. For an equilibrium sampler, initialization
affects how quickly the chain approaches the target.

## Transition dynamics

A transition kernel gives the distribution of the next state given the
current one.

\[
X_{k+1} \sim K_{\theta,k}(X_k,\cdot).
\]

**Equilibrium.** The chain should converge to \(p_\theta\) from the chosen
initial distribution. At equilibrium, a transition preserves \(p_\theta\).

\[
p_\theta K_\theta = p_\theta.
\]

**Transport.** Compose transitions to move the source distribution toward
the target. After \(N\) steps, the output distribution is

\[
p_N = p_0 K_{\theta,0}\cdots K_{\theta,N-1}.
\]

A one-step generator applies a single learned map, \(X_1=T_\theta(X_0)\).

For an iterative sampler, each row of `x0` holds one initial state.

```python
model.eval()
samples = sampler(model, x0, n_steps=steps)
```

## Numerical integration

When the model specifies continuous dynamics, an integrator approximates
each transition over a time interval. A learned map can advance the state
directly.

**Fixed steps** follow a prescribed time grid. **Adaptive steps** adjust
the step size using a local error estimate.

One step can evaluate the model several times. When comparing solvers,
check sample quality at the same number of function evaluations (NFE).

[Sampling examples](../examples/10-sampling/index.md) · [Training](training.md)

<details id="samplers" markdown="1">
<summary>Samplers</summary>

<!-- torchebm:table samplers -->

</details>

<details id="integrators" markdown="1">
<summary>Integrators</summary>

<!-- torchebm:table integrators -->

</details>
