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
  .md-content h1:first-child { display: none; }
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

## Overview

Train a neural network on your data and generate new samples from noise.
[Train your first flow](getting_started/index.md), explore
[one-step generation with MeanFlow](examples/20-training/07-flow-maps/02-meanflow-2d.md)
or [compare training objectives](examples/20-training/index.md).

---

## In Action

<div class="home-demos">
  <figure class="home-demo">
    <img src="assets/animations/8gaussians_flow.gif" alt="Equilibrium matching on eight gaussians" loading="lazy">
    <figcaption>Eight-gaussians distribution</figcaption>
  </figure>
  <figure class="home-demo">
    <img src="assets/animations/circles_flow.gif" alt="Equilibrium matching on circles" loading="lazy">
    <figcaption>Circles distribution</figcaption>
  </figure>
</div>

<p class="home-demo-caption">Equilibrium matching with different interpolants transporting noise onto structured distributions.</p>

---

## Core Components

<p class="home-components-intro">Start with a PyTorch <code>nn.Module</code> and choose how to train it and draw samples.</p>

<div class="home-components">
  <a href="api/torchebm/models/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#models"/></svg>
    <span><strong>Models</strong>Use a diffusion transformer, a time-conditioned MLP or your own network.</span>
  </a>
  <a href="api/torchebm/couplings/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#couplings"/></svg>
    <span><strong>Couplings</strong>Pair noise with data at random or use optimal transport to reduce travel distance.</span>
  </a>
  <a href="api/torchebm/interpolants/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#interpolants"/></svg>
    <span><strong>Interpolants</strong>Define a path between each pair using a linear, cosine or diffusion schedule.</span>
  </a>
  <a href="api/torchebm/losses/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#losses"/></svg>
    <span><strong>Losses</strong>Train with contrastive divergence, score matching, flow matching or MeanFlow.</span>
  </a>
  <a href="api/torchebm/samplers/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#samplers"/></svg>
    <span><strong>Samplers</strong>Draw samples with Langevin dynamics, Hamiltonian Monte Carlo or a learned flow.</span>
  </a>
  <a href="api/torchebm/integrators/">
    <svg viewBox="0 0 32 32" aria-hidden="true"><use xlink:href="assets/images/components.svg#integrators"/></svg>
    <span><strong>Integrators</strong>Step through the dynamics with fixed or adaptive solvers, from Heun to Dopri5.</span>
  </a>
</div>

<p class="home-component-links">More APIs <a href="api/torchebm/core/">Core</a> &middot; <a href="api/torchebm/datasets/">Datasets</a> &middot; <a href="api/torchebm/utils/">Utils</a> &middot; <a href="api/torchebm/cuda/">CUDA</a></p>

---

## Quick Start

```bash
pip install torchebm
```

Train **EqM-XL/2** with
[equilibrium matching](https://arxiv.org/abs/2510.02300) on ImageNet 256
latents `x1` with labels `y` at times `t`:

```python title="equilibrium_matching.py"
model = dit_xl_2(input_size=32, in_channels=4, num_classes=1000, time_invariant=True)
path, loss_fn = LinearInterpolant(), EquilibriumMatchingLoss()
sampler = NesterovSampler(step_size=0.0017, momentum=0.3, lookahead_only=True,
                          prediction_type="velocity")

x_t, u_t = path(torch.randn_like(x1), x1, t)
loss = loss_fn(model(x_t, y=y), u_t, t)
samples = sampler(model, torch.randn_like(x1), n_steps=249, model_kwargs={"y": y})
```

??? example "Full setup as in the paper: VAE moments encoded once, EMA, guidance and decoding"

    ```python title="train_imagenet.py"
    import torch
    from diffusers.models import AutoencoderKL
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision import datasets, transforms
    from torchebm.interpolants import LinearInterpolant
    from torchebm.losses import EquilibriumMatchingLoss
    from torchebm.models import ClassifierFreeGuidance, dit_xl_2
    from torchebm.samplers import NesterovSampler

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = datasets.ImageFolder("imagenet/train", transform)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").cuda()

    moments = torch.empty(len(dataset), 2, 8, 32, 32, dtype=torch.float16)
    with torch.no_grad():
        for i, (images, _) in enumerate(DataLoader(dataset, batch_size=256, num_workers=8)):
            for mirror, view in enumerate([images, images.flip(-1)]):
                latent = vae.encode(view.cuda()).latent_dist
                moments[256 * i : 256 * i + len(view), mirror] = torch.cat([latent.mean, latent.std], 1)
    labels = torch.tensor(dataset.targets)
    loader = DataLoader(TensorDataset(moments, labels), batch_size=256, shuffle=True, drop_last=True)

    model = dit_xl_2(
        input_size=32, in_channels=4, num_classes=1000, class_dropout_prob=0.1,
        time_invariant=True,
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9999))
    path, loss_fn = LinearInterpolant(), EquilibriumMatchingLoss()

    for epoch in range(1400):
        for batch, y in loader:
            mirror = torch.randint(2, (len(y),))
            mean, std = batch[torch.arange(len(y)), mirror].cuda().float().chunk(2, dim=1)
            x1, y = (mean + std * torch.randn_like(std)) * 0.18215, y.cuda()
            x0, t = torch.randn_like(x1), torch.rand(len(x1), device="cuda")
            x_t, u_t = path(x0, x1, t)
            loss = loss_fn(model(x_t, y=y), u_t, t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema.update_parameters(model)

    guided = ClassifierFreeGuidance(
        ema.module.eval(), guidance_scale=1.5, null_condition=1000, guide_channels=3
    )
    sampler = NesterovSampler(
        step_size=0.0017, momentum=0.3, lookahead_only=True, prediction_type="velocity"
    )
    y = torch.randint(1000, (64,), device="cuda")
    noise = torch.randn(64, 4, 32, 32, device="cuda")
    latents = sampler(guided, noise, n_steps=249, model_kwargs={"y": y})
    with torch.no_grad():
        samples = vae.decode(latents / 0.18215).sample
    ```

<div class="home-actions" markdown="span">
  [Try equilibrium matching in 2D :octicons-arrow-right-16:](examples/20-training/03-equilibrium-matching/01-equilibrium-matching-2d.md){ .md-button .home-secondary-btn }
</div>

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
