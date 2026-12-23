---
title: Training
description: Learning objectives, training targets and parameter updates in TorchEBM.
icon: material/target
---

# Training

## Learning objectives

For an explicit loss, training minimizes its expectation over batches
\(\xi \sim q\), including any sampled noise and times.

\[
\min_\theta \; \mathbb{E}_{\xi \sim q}
\big[\ell_\theta(\xi)\big].
\]

The optimizer only needs a gradient estimate. For an
[energy-based model](index.md#energy-based-formulation), let
\(g_\theta(x)=\nabla_\theta E_\theta(x)\). The gradient of the expected
negative log-likelihood is

\[
\nabla_\theta \mathcal L
= \mathbb E_{p_{\rm data}}[g_\theta]
- \mathbb E_{p_\theta}[g_\theta].
\]

Data and model samples estimate the two terms without evaluating the normalizer.

## Target construction

**Direct generation.** A loss can compare batches of generated and real
samples without assigning a target to each noise input.

<span id="interpolants-and-couplings"></span>
**Path prediction.** A coupling pairs source and data samples
\((X_0,X_1)\sim\pi\). An interpolant gives the state at time \(t\).

\[
X_t=I_t(X_0,X_1).
\]

For a velocity model, the target is \(u_t=\partial_t I_t(X_0,X_1)\).

## Parameter updates

The interpolant returns the state and velocity together. Backpropagation
computes the gradient used by the optimizer.

```python
for x0, x1, t in batches:
    x_t, u_t = interpolant(x0, x1, t)
    loss = loss_fn(model(x_t, t), u_t)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

[Training examples](../examples/20-training/index.md) · [Sampling](sampling.md)

<details id="losses" markdown="1">
<summary>Losses</summary>

<!-- torchebm:table losses -->

</details>

<details id="couplings" markdown="1">
<summary>Couplings</summary>

<!-- torchebm:table couplings -->

</details>

<details id="interpolants" markdown="1">
<summary>Interpolants</summary>

<!-- torchebm:table interpolants -->

</details>
