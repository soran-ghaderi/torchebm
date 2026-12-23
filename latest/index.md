TorchEBM

Scalable generative modeling in PyTorch EBMs - Diffusion - Flow matching - One-step generators

[Get Started](<https://soran-ghaderi.github.io/torchebm/latest/getting_started/index.md>)

[![PyPI](<https://img.shields.io/pypi/v/torchebm?style=flat-square&label=pypi&color=3b82f6>)](<https://pypi.org/project/torchebm/>) [![License](<https://img.shields.io/github/license/soran-ghaderi/torchebm?style=flat-square&color=14b8a6>)](<https://github.com/soran-ghaderi/torchebm/blob/master/LICENSE>) [[![Ask DeepWiki](<https://img.shields.io/badge/ask-DeepWiki-8b5cf6?style=flat-square>)](<https://img.shields.io/badge/ask-DeepWiki-8b5cf6?style=flat-square>)](<https://deepwiki.com/soran-ghaderi/torchebm>) [![Build](<https://img.shields.io/github/actions/workflow/status/soran-ghaderi/torchebm/tag-release.yml?branch=master&style=flat-square&label=build>)](<https://github.com/soran-ghaderi/torchebm/actions>) [![Docs](<https://img.shields.io/github/actions/workflow/status/soran-ghaderi/torchebm/docs_ci.yml?branch=master&style=flat-square&label=docs>)](<https://github.com/soran-ghaderi/torchebm/actions>) [![Downloads](<https://img.shields.io/pepy/dt/torchebm?style=flat-square&label=downloads&color=f97316>)](<https://pepy.tech/project/torchebm>) [![Python](<https://img.shields.io/pypi/pyversions/torchebm?style=flat-square&label=python&color=c7ff00>)](<https://pypi.org/project/torchebm/>) [[![DOI](<https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22146744-ec4899?style=flat-square>)](<https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22146744-ec4899?style=flat-square>)](<https://doi.org/10.5281/zenodo.22146744>)

![ImageNet-256 samples from MFM-XL/2: a snow leopard, a macaw, a husky, a tree frog, a monarch butterfly, a red panda and a jellyfish](<https://soran-ghaderi.github.io/torchebm/latest/assets/images/mixed-field-matching/imagenet_samples.webp>)

ImageNet 256×256 samples from [MFM-XL/2](<#trained-with-torchebm>), trained with TorchEBM

---

## From noise to data

Each model starts with the same 2,048 noise samples. NFE counts model evaluations.

32 NFE [Flow Matching ↗](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/06-flow-matching/01-flow-matching-2d/index.md>) Pinwheel

12 NFE [Mixed-Field Matching ↗](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/09-mixed-field-matching/01-mixed-field-matching-2d/index.md>) Checkerboard

1 NFE [MeanFlow ↗](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/07-flow-maps/02-meanflow-2d/index.md>) TorchEBM

1 NFE [Drifting ↗](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/08-one-step-generators/01-drifting-2d/index.md>) Eight Gaussians

Show target

[Train your first flow](<https://soran-ghaderi.github.io/torchebm/latest/getting_started/index.md>) or [compare training objectives](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/index.md>).

---

## Quick Start

Terminal

```bash
pip install torchebm
```

Train **DiT-S/2** with [Drifting](<https://arxiv.org/abs/2602.04770>) to generate ImageNet 256×256 latents in one forward pass.

For one training step, group the VAE latents by class. On GPU, `real` has shape `(classes, samples, 4, 32, 32)` and `labels` holds one class ID per group.

drifting.py

```python
import torch
from torchebm.losses import DriftingLoss
from torchebm.models import dit_s_2

model = dit_s_2(
    input_size=32, in_channels=4, num_classes=1000, time_invariant=True
).cuda()
loss_fn = DriftingLoss()
optimizer = torch.optim.AdamW(
    model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0
)

groups, n = real.shape[:2]
noise = torch.randn_like(real.flatten(0, 1))
generated = model(noise, y=labels.repeat_interleave(n))
loss = loss_fn(generated.reshape(groups, n, -1), real.flatten(2))

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

This step matches the latents directly. The paper also matches features from a frozen encoder.

---

## Core Components

More APIs [Core](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/core/index.md>) · [Datasets](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/datasets/index.md>) · [Utils](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/utils/index.md>) · [CUDA](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/cuda/index.md>)

---

## Trained with TorchEBM

[Mixed-Field Matching →](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/losses/mixed_field_matching/index.md>) 2026 · Preprint soon MFM-XL/2 · ImageNet 256×256 Guided FID 1.94 · 3.5M steps

Used TorchEBM in your research? [Share your paper ↗](<https://github.com/soran-ghaderi/torchebm/discussions/new?category=show-and-tell>)

---

## Citation

If TorchEBM is useful in your research, please cite it:

citation.bib

```bibtex
@misc{ghaderi2024torchebm,
  author       = {Ghaderi, Soran},
  title        = {{TorchEBM}: A Composable {PyTorch} Library for Energy-Based and Transport-Based Generative Modeling},
  year         = {2024},
  howpublished = {\url{https://github.com/soran-ghaderi/torchebm}},
  doi          = {10.5281/zenodo.22146744},
}
```

MIT License · [Issues](<https://github.com/soran-ghaderi/torchebm/issues>) · [Contributing](<https://soran-ghaderi.github.io/torchebm/latest/developer_guide/index.md>) · [GitHub](<https://github.com/soran-ghaderi/torchebm>)
