# Training

## Learning objectives

For an explicit loss, training minimizes its expectation over batches \\(\\xi \\sim q\\), including any sampled noise and times.

\\\[ \\min\_\\theta \\; \\mathbb{E}\_{\\xi \\sim q} \\big\[\\ell\_\\theta(\\xi)\\big\]. \\\]

The optimizer only needs a gradient estimate. For an [energy-based model](<https://soran-ghaderi.github.io/torchebm/latest/concepts/index.md#energy-based-formulation>), let \\(g\_\\theta(x)=\\nabla\_\\theta E\_\\theta(x)\\). The gradient of the expected negative log-likelihood is

\\\[ \\nabla\_\\theta \\mathcal L = \\mathbb E\_{p\_{\\rm data}}\[g\_\\theta\] - \\mathbb E\_{p\_\\theta}\[g\_\\theta\]. \\\]

Data and model samples estimate the two terms without evaluating the normalizer.

## Target construction

**Direct generation.** A loss can compare batches of generated and real samples without assigning a target to each noise input.

**Path prediction.** A coupling pairs source and data samples \\((X\_0,X\_1)\\sim\\pi\\). An interpolant gives the state at time \\(t\\).

\\\[ X\_t=I\_t(X\_0,X\_1). \\\]

For a velocity model, the target is \\(u\_t=\\partial\_t I\_t(X\_0,X\_1)\\).

## Parameter updates

The interpolant returns the state and velocity together. Backpropagation computes the gradient used by the optimizer.

Python

```python
for x0, x1, t in batches:
    x_t, u_t = interpolant(x0, x1, t)
    loss = loss_fn(model(x_t, t), u_t)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

[Training examples](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/index.md>) · [Sampling](<https://soran-ghaderi.github.io/torchebm/latest/concepts/sampling/index.md>)

**Losses**

| Class | Summary |
| --- | --- |
| [`ContrastiveDivergenceLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/contrastive_divergence/index.md#torchebm.losses.contrastive_divergence.ContrastiveDivergenceLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>ContrastiveDivergenceLoss</code>") | Contrastive divergence loss on the energies of data and model samples. |
| [`ScoreMatchingLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/score_matching/index.md#torchebm.losses.score_matching.ScoreMatchingLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>ScoreMatchingLoss</code>") | Score matching loss (Hyvärinen, 2005) on a score and its divergence. |
| [`DenoisingScoreMatchingLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/score_matching/index.md#torchebm.losses.score_matching.DenoisingScoreMatchingLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>DenoisingScoreMatchingLoss</code>") | Denoising score matching loss (Vincent, 2011). |
| [`SlicedScoreMatchingLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/score_matching/index.md#torchebm.losses.score_matching.SlicedScoreMatchingLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>SlicedScoreMatchingLoss</code>") | Sliced score matching loss (Song et al., 2019). |
| [`EquilibriumMatchingLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/equilibrium_matching/index.md#torchebm.losses.equilibrium_matching.EquilibriumMatchingLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>EquilibriumMatchingLoss</code>") | Equilibrium Matching (EqM) training loss. |
| [`MixedFieldMatchingLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/mixed_field_matching/index.md#torchebm.losses.mixed_field_matching.MixedFieldMatchingLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>MixedFieldMatchingLoss</code>") | Mixed-field matching loss (Ghaderi et al., 2026). |
| [`FlowMatchingLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/flow_matching/index.md#torchebm.losses.flow_matching.FlowMatchingLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>FlowMatchingLoss</code>") | Conditional Flow Matching training loss. |
| [`EnergyMatchingLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/energy_matching/index.md#torchebm.losses.energy_matching.EnergyMatchingLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>EnergyMatchingLoss</code>") | Energy Matching (EM) training loss. |
| [`ShortcutLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/flow_map/index.md#torchebm.losses.flow_map.ShortcutLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>ShortcutLoss</code>") | Self-consistency loss of shortcut models (Frans et al., 2024). |
| [`MeanFlowLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/flow_map/index.md#torchebm.losses.flow_map.MeanFlowLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>MeanFlowLoss</code>") | MeanFlow loss for one-step generation (Geng et al., 2025). |
| [`DriftingLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/drifting/index.md#torchebm.losses.drifting.DriftingLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>DriftingLoss</code>") | Drifting loss for one-step generators (Deng et al., 2026). |
| [`WFlowLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/w_flow/index.md#torchebm.losses.w_flow.WFlowLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>WFlowLoss</code>") | W-Flow loss for one-step generators (Han et al., 2026). |
| [`StopGradientLoss`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/stop_gradient/index.md#torchebm.losses.stop_gradient.StopGradientLoss> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>StopGradientLoss</code>") | Stop-gradient loss with a pluggable target. |

**Couplings**

| Class | Summary |
| --- | --- |
| [`IndependentCoupling`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/couplings/independent/index.md#torchebm.couplings.independent.IndependentCoupling> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>IndependentCoupling</code>") | Identity coupling: keep the incoming pairing. |
| [`ExactOTCoupling`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/couplings/ot/index.md#torchebm.couplings.ot.ExactOTCoupling> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>ExactOTCoupling</code>") | Exact minibatch optimal-transport coupling. |
| [`SinkhornCoupling`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/couplings/ot/index.md#torchebm.couplings.ot.SinkhornCoupling> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>SinkhornCoupling</code>") | Entropic minibatch optimal-transport coupling. |
| [`GreedyCoupling`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/couplings/ot/index.md#torchebm.couplings.ot.GreedyCoupling> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>GreedyCoupling</code>") | Greedy approximate optimal-transport coupling. |
| [`UnbalancedSinkhornCoupling`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/couplings/ot/index.md#torchebm.couplings.ot.UnbalancedSinkhornCoupling> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>UnbalancedSinkhornCoupling</code>") | Unbalanced entropic optimal-transport coupling with per-pair weights. |

**Interpolants**

| Class | Summary |
| --- | --- |
| [`LinearInterpolant`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/interpolants/linear/index.md#torchebm.interpolants.linear.LinearInterpolant> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>LinearInterpolant</code>") | Linear interpolant between noise and data distributions. |
| [`CosineInterpolant`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/interpolants/cosine/index.md#torchebm.interpolants.cosine.CosineInterpolant> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>CosineInterpolant</code>") | Cosine (geodesic variance preserving) interpolant. |
| [`VariancePreservingInterpolant`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/interpolants/variance_preserving/index.md#torchebm.interpolants.variance_preserving.VariancePreservingInterpolant> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>VariancePreservingInterpolant</code>") | Variance preserving (VP) interpolant with linear beta schedule. |
| [`VarianceExplodingInterpolant`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/interpolants/variance_exploding/index.md#torchebm.interpolants.variance_exploding.VarianceExplodingInterpolant> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>VarianceExplodingInterpolant</code>") | Variance exploding (VE) interpolant with a geometric noise schedule. |
