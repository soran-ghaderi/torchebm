---
title: Generative Modeling in PyTorch
social:
  cards_layout_options:
    title: Documentation
hide:
  - navigation
  - toc
icon: octicons/home-fill-16
---

<style>
  .md-content__inner > h1:first-of-type { display: none; }
</style>

<div class="home-top">
  <svg viewBox="0 0 100 91" fill="none" xmlns="http://www.w3.org/2000/svg" class="home-nabla" aria-hidden="true">
    <polygon points="27.9,26.9 18.8,26.9 54.6,89.0 95.0,19.0 90.4,11.1 54.6,73.1" fill="#A1A3AA" stroke="#101114" stroke-width="1" stroke-linejoin="bevel"/>
    <polygon points="72.1,26.9 76.7,19.0 5.0,19.0 45.4,89.0 54.6,89.0 18.8,26.9" fill="#C7FF00" stroke="#101114" stroke-width="1" stroke-linejoin="bevel"/>
    <polygon points="50.0,65.1 54.6,73.1 90.4,11.0 9.6,11.1 5.0,19.0 76.7,19.0" fill="#46484F" stroke="#101114" stroke-width="1" stroke-linejoin="bevel"/>
  </svg>

  <div class="home-title">
    Torch<span class="home-ebm">EBM</span>
  </div>

  <p class="home-tagline">
    Scalable generative modeling in PyTorch
    <span class="home-tagline-methods">EBMs - Diffusion - Flow matching - One-step generators</span>
  </p>

  <div class="home-actions">
    <a href="getting_started/" class="md-button md-button--primary">
      Get Started
    </a>
    <a href="https://github.com/soran-ghaderi/torchebm" class="md-button home-secondary-btn" target="_blank" rel="noopener">
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 496 512" aria-hidden="true"><path d="M165.9 397.4c0 2-2.3 3.6-5.2 3.6-3.3.3-5.6-1.3-5.6-3.6 0-2 2.3-3.6 5.2-3.6 3-.3 5.6 1.3 5.6 3.6zm-31.1-4.5c-.7 2 1.3 4.3 4.3 4.9 2.6 1 5.6 0 6.2-2s-1.3-4.3-4.3-5.2c-2.6-.7-5.5.3-6.2 2.3zm44.2-1.7c-2.9.7-4.9 2.6-4.6 4.9.3 2 2.9 3.3 5.9 2.6 2.9-.7 4.9-2.6 4.6-4.6-.3-1.9-3-3.2-5.9-2.9zM244.8 8C106.1 8 0 113.3 0 252c0 110.9 69.8 205.8 169.5 239.2 12.8 2.3 17.3-5.6 17.3-12.1 0-6.2-.3-40.4-.3-61.4 0 0-70 15-84.7-29.8 0 0-11.4-29.1-27.8-36.6 0 0-22.9-15.7 1.6-15.4 0 0 24.9 2 38.6 25.8 21.9 38.6 58.6 27.5 72.9 20.9 2.3-16 8.8-27.1 16-33.7-55.9-6.2-112.3-14.3-112.3-110.5 0-27.5 7.6-41.3 23.6-58.9-2.6-6.5-11.1-33.3 2.6-67.9 20.9-6.5 69 27 69 27 20-5.6 41.5-8.5 62.8-8.5s42.8 2.9 62.8 8.5c0 0 48.1-33.6 69-27 13.7 34.7 5.2 61.4 2.6 67.9 16 17.7 25.8 31.5 25.8 58.9 0 96.5-58.9 104.2-114.8 110.5 9.2 7.9 17 22.9 17 46.4 0 33.7-.3 75.4-.3 83.6 0 6.5 4.6 14.4 17.3 12.1C428.2 457.8 496 362.9 496 252 496 113.3 383.5 8 244.8 8zM97.2 352.9c-1.3 1-1 3.3.7 5.2 1.6 1.6 3.9 2.3 5.2 1 1.3-1 1-3.3-.7-5.2-1.6-1.6-3.9-2.3-5.2-1zm-10.8-8.1c-.7 1.3.3 2.9 2.3 3.9 1.6 1 3.6.7 4.3-.7.7-1.3-.3-2.9-2.3-3.9-2-.6-3.6-.3-4.3.7zm32.4 35.6c-1.6 1.3-1 4.3 1.3 6.2 2.3 2.3 5.2 2.6 6.5 1 1.3-1.3.7-4.3-1.3-6.2-2.2-2.3-5.2-2.6-6.5-1zm-11.4-14.7c-1.6 1-1.6 3.6 0 5.9 1.6 2.3 4.3 3.3 5.6 2.3 1.6-1.3 1.6-3.9 0-6.2-1.4-2.3-4-3.3-5.6-2z"/></svg>
      View on GitHub
      <span class="home-star-count" data-stars="soran-ghaderi/torchebm" hidden><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 .587l3.668 7.568L24 9.306l-6 5.848 1.416 8.259L12 19.446l-7.416 3.967L6 15.154 0 9.306l8.332-1.151z"/></svg><span class="home-star-count-value"></span></span>
    </a>
  </div>
</div>

<div class="home-badges">
  <a href="https://pypi.org/project/torchebm/"><img alt="PyPI" src="https://img.shields.io/pypi/v/torchebm?style=flat-square&label=pypi&color=3b82f6" loading="lazy"></a>
  <a href="https://github.com/soran-ghaderi/torchebm/blob/master/LICENSE"><img alt="License" src="https://img.shields.io/github/license/soran-ghaderi/torchebm?style=flat-square&color=14b8a6" loading="lazy"></a>
  <a href="https://deepwiki.com/soran-ghaderi/torchebm"><img alt="Ask DeepWiki" src="https://img.shields.io/badge/ask-DeepWiki-8b5cf6?style=flat-square" loading="lazy"></a>
  <a href="https://github.com/soran-ghaderi/torchebm/actions"><img alt="Build" src="https://img.shields.io/github/actions/workflow/status/soran-ghaderi/torchebm/tag-release.yml?branch=master&style=flat-square&label=build" loading="lazy"></a>
  <a href="https://github.com/soran-ghaderi/torchebm/actions"><img alt="Docs" src="https://img.shields.io/github/actions/workflow/status/soran-ghaderi/torchebm/docs_ci.yml?branch=master&style=flat-square&label=docs" loading="lazy"></a>
  <a href="https://pepy.tech/project/torchebm"><img alt="Downloads" src="https://img.shields.io/pepy/dt/torchebm?style=flat-square&label=downloads&color=f97316" loading="lazy"></a>
  <a href="https://pypi.org/project/torchebm/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/torchebm?style=flat-square&label=python&color=c7ff00" loading="lazy"></a>
  <a href="https://doi.org/10.5281/zenodo.22146744"><img alt="DOI" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22146744-ec4899?style=flat-square" loading="lazy"></a>
</div>

<figure class="home-samples">
  <img class="off-glb" src="assets/images/mixed-field-matching/imagenet_samples.webp" width="2388" height="336" alt="ImageNet-256 samples from MFM-XL/2: a snow leopard, a macaw, a husky, a tree frog, a monarch butterfly, a red panda and a jellyfish">
  <figcaption>ImageNet 256&times;256 samples from <a href="#trained-with-torchebm">MFM-XL/2</a>, trained with TorchEBM</figcaption>
</figure>


---

## From noise to data { #in-action }

<div class="generation" data-generation>
  <div class="generation-heading">Each model starts with the same 2,048 noise samples. NFE counts model evaluations.</div>
  <div class="generation-grid">
    <div class="generation-card" data-method="flow">
      <canvas width="480" height="480" role="img" aria-label="Flow Matching on Pinwheel"></canvas>
      <div class="generation-info">
        <span class="generation-tag">32 NFE</span>
        <a href="examples/20-training/06-flow-matching/01-flow-matching-2d/" aria-label="Flow Matching example">Flow Matching <span aria-hidden="true">↗</span></a>
        <span class="generation-detail">Pinwheel</span>
      </div>
    </div>
    <div class="generation-card" data-method="mixed">
      <canvas width="480" height="480" role="img" aria-label="Mixed-Field Matching on Checkerboard"></canvas>
      <div class="generation-info">
        <span class="generation-tag">12 NFE</span>
        <a href="examples/20-training/09-mixed-field-matching/01-mixed-field-matching-2d/" aria-label="Mixed-Field Matching example">Mixed-Field Matching <span aria-hidden="true">↗</span></a>
        <span class="generation-detail">Checkerboard</span>
      </div>
    </div>
    <div class="generation-card" data-method="meanflow">
      <canvas width="480" height="480" role="img" aria-label="MeanFlow on TorchEBM"></canvas>
      <div class="generation-info">
        <span class="generation-tag">1 NFE</span>
        <a href="examples/20-training/07-flow-maps/02-meanflow-2d/" aria-label="MeanFlow example">MeanFlow <span aria-hidden="true">↗</span></a>
        <span class="generation-detail">TorchEBM</span>
      </div>
    </div>
    <div class="generation-card" data-method="drifting">
      <canvas width="480" height="480" role="img" aria-label="Drifting on Eight Gaussians"></canvas>
      <div class="generation-info">
        <span class="generation-tag">1 NFE</span>
        <a href="examples/20-training/08-one-step-generators/01-drifting-2d/" aria-label="Drifting example">Drifting <span aria-hidden="true">↗</span></a>
        <span class="generation-detail">Eight Gaussians</span>
      </div>
    </div>
  </div>
  <div class="generation-controls" hidden>
    <button type="button" data-toggle aria-label="Pause">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path class="pause" d="M5 4h5v16H5zm9 0h5v16h-5z"/><path class="play" d="M6 3v18l15-9z"/></svg>
    </button>
    <button type="button" data-replay aria-label="Replay">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 11a9 9 0 1 1 2.5 7M3 4v7h7"/></svg>
    </button>
    <input type="range" aria-label="Sampling progress" min="0" max="32" step="any" value="0">
    <button type="button" data-target aria-pressed="false">Show target</button>
  </div>
  <span class="generation-status" role="status"></span>
</div>

[Train your first flow](getting_started/index.md) or [compare training objectives](examples/20-training/index.md).

---

## Quick Start

```bash
pip install torchebm
```

Train **DiT-S/2** with [Drifting](https://arxiv.org/abs/2602.04770) to generate
ImageNet 256×256 latents in one forward pass.

For one training step, group the VAE latents by class. On GPU, `real` has shape
`(classes, samples, 4, 32, 32)` and `labels` holds one class ID per group.

```python title="drifting.py"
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

<div class="home-actions" markdown="span">
  [Feature matching and guidance :octicons-arrow-right-16:](api/torchebm/losses/drifting/#torchebm.losses.drifting.DriftingLoss){ .md-button .home-secondary-btn }
  [Drifting in 2D :octicons-arrow-right-16:](examples/20-training/08-one-step-generators/01-drifting-2d.md){ .md-button .home-secondary-btn }
</div>

---

## Core Components

<div class="home-components">
  <a href="api/torchebm/models/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#models"/></svg>
    <span><strong>Models</strong>DiT and MLP</span>
  </a>
  <a href="api/torchebm/couplings/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#couplings"/></svg>
    <span><strong>Couplings</strong>Random or optimal pairing</span>
  </a>
  <a href="api/torchebm/interpolants/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#interpolants"/></svg>
    <span><strong>Interpolants</strong>Paths from noise to data</span>
  </a>
  <a href="api/torchebm/losses/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#losses"/></svg>
    <span><strong>Losses</strong>Training objectives</span>
  </a>
  <a href="api/torchebm/samplers/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#samplers"/></svg>
    <span><strong>Samplers</strong>MCMC and learned flows</span>
  </a>
  <a href="api/torchebm/integrators/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#integrators"/></svg>
    <span><strong>Integrators</strong>Fixed and adaptive solvers</span>
  </a>
</div>

<p class="home-component-links">More APIs <a href="api/torchebm/core/">Core</a> &middot; <a href="api/torchebm/datasets/">Datasets</a> &middot; <a href="api/torchebm/utils/">Utils</a> &middot; <a href="api/torchebm/cuda/">CUDA</a></p>

---

## Trained with TorchEBM

<div class="home-paper">
  <a class="home-paper-title" href="api/torchebm/losses/mixed_field_matching/">Mixed-Field Matching <span aria-hidden="true">&rarr;</span></a>
  <span class="home-paper-meta">2026 &middot; Preprint soon</span>
  <span class="home-paper-result">MFM-XL/2 &middot; ImageNet 256&times;256 <span>Guided FID 1.94 &middot; 3.5M steps</span></span>
</div>

<p class="home-papers-note">Used TorchEBM in your research? <a href="https://github.com/soran-ghaderi/torchebm/discussions/new?category=show-and-tell">Share your paper <span aria-hidden="true">&nearr;</span></a></p>

---

## Citation

If TorchEBM is useful in your research, please cite it:

```bibtex
@misc{ghaderi2024torchebm,
  author       = {Ghaderi, Soran},
  title        = {{TorchEBM}: A Composable {PyTorch} Library for Energy-Based and Transport-Based Generative Modeling},
  year         = {2024},
  howpublished = {\url{https://github.com/soran-ghaderi/torchebm}},
  doi          = {10.5281/zenodo.22146744},
}
```

<p class="home-footer">
  MIT License &middot;
  <a href="https://github.com/soran-ghaderi/torchebm/issues">Issues</a> &middot;
  <a href="developer_guide/">Contributing</a> &middot;
  <a href="https://github.com/soran-ghaderi/torchebm">GitHub</a>
</p>
