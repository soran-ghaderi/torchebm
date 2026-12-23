# `torchebm.models`

Neural network backbones, wrappers and their components.

A backbone can be trained with different losses, a loss can train different backbones, and a sampler works with any model whose call signature matches. The layers the backbones are built from are in `torchebm.models.components`.

Modules:

| Name | Description |
| --- | --- |
| `backbone` | Internal machinery shared by the conditioned backbones. Not public API. |
| `components` | Reusable neural network components for TorchEBM models. |
| `dit` |  |
| `functional` | Functional model operations. |
| `mlp` |  |
| `wrappers` |  |
