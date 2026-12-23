# `torchebm.interpolants`

Stochastic interpolants for generative modeling.

Interpolants define conditional probability paths between source (noise) and target (data) distributions, parameterized by schedules α(t) and σ(t).

Modules:

| Name | Description |
| --- | --- |
| `cosine` | Cosine interpolant (geodesic variance preserving). |
| `interpolant_utils` |  |
| `linear` | Linear interpolant (optimal transport interpolant). |
| `variance_exploding` | Variance exploding interpolant (NCSN / VE-SDE schedule). |
| `variance_preserving` | Variance preserving interpolant (DDPM-style schedule). |
