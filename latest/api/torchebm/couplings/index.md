# `torchebm.couplings`

Minibatch couplings for pairing source and target samples.

A coupling reorders (or resamples) a minibatch of source samples \\(x\_0\\) against targets \\(x\_1\\) before interpolation, so that transport happens along efficient pairs (OT-CFM, rectified flow, Energy Matching warm-up).

Couplings are lazy-loaded to avoid importing every submodule at package import time. Direct imports still work: `from torchebm.couplings import SinkhornCoupling`.

Modules:

| Name | Description |
| --- | --- |
| `coupling_utils` | Registry and resolver for minibatch couplings. |
| `independent` | Independent (identity) coupling. |
| `model_induced` | Model-induced couplings: pair \\((x\_0, \\Phi(x\_0))\\) from a learned map. |
| `ot` | Minibatch optimal-transport couplings. |
