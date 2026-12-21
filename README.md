<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/images/logo_with_text.svg" alt="TorchEBM Logo" width="350">
</p>

<p align="center" style="margin-bottom: 20px;">
    <a href="https://pypi.org/project/torchebm/" target="_blank" title="PyPI version">
        <img alt="PyPI" src="https://img.shields.io/pypi/v/torchebm?style=flat-square&color=blue">
    </a>
    <a href="https://github.com/soran-ghaderi/torchebm/blob/master/LICENSE" target="_blank" title="License">
        <img alt="License" src="https://img.shields.io/github/license/soran-ghaderi/torchebm?style=flat-square&color=brightgreen">
    </a>
    <a href="https://github.com/soran-ghaderi/torchebm" target="_blank" title="GitHub Repo Stars">
        <img alt="GitHub Stars" src="https://img.shields.io/github/stars/soran-ghaderi/torchebm?style=social">
    </a>
    <a href="https://deepwiki.com/soran-ghaderi/torchebm"><img src="https://deepwiki.com/badge.svg" alt="Ask DeepWiki"></a>
    <a href="https://github.com/soran-ghaderi/torchebm/actions" target="_blank" title="Build Status">
      <img alt="Build Status" src="https://img.shields.io/github/actions/workflow/status/soran-ghaderi/torchebm/tag-release.yml?branch=master&style=flat-square&label=build">
    </a>
    <a href="https://github.com/soran-ghaderi/torchebm/actions" target="_blank" title="Documentation">
      <img alt="Docs" src="https://img.shields.io/github/actions/workflow/status/soran-ghaderi/torchebm/docs_ci.yml?branch=master&style=flat-square&label=docs">
    </a>
    <a href="https://pepy.tech/project/torchebm" target="_blank" title="Downloads">
        <img alt="Downloads" src="https://static.pepy.tech/badge/torchebm?style=flat-square">
    </a>
    <a href="https://pypi.org/project/torchebm/" target="_blank" title="Python Versions">
        <img alt="Python Versions" src="https://img.shields.io/pypi/pyversions/torchebm?style=flat-square">
    </a>
    <a href="https://doi.org/10.5281/zenodo.22146744" target="_blank" title="DOI">
        <img alt="DOI" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22146744-blue?style=flat-square">
    </a>
</p>

<h1 align="center">Scalable generative modeling in PyTorch</h1>
<h3 align="center">EBMs - Diffusion - Flow matching - One-step generators</h3>

<p align="center">
  <img src="./docs/assets/images/mixed-field-matching/imagenet_samples.webp" alt="Generated images including a snow leopard, macaw, husky and tree frog"/>
  <br>
  <em>ImageNet 256×256 samples from <a href="#trained-with-torchebm">MFM-XL/2</a>, trained with TorchEBM.</em>
</p>

## What is ∇ TorchEBM 🍓?

Train generative models in PyTorch and generate new samples from noise. [Train your first flow](https://soran-ghaderi.github.io/torchebm/latest/getting_started/) or [compare training objectives](https://soran-ghaderi.github.io/torchebm/latest/examples/). The same components work across model families.

| Component | Role | Package |
|---|---|---|
| **Model** | the energy or vector field | `torchebm.core`, `torchebm.models` |
| **Interpolant** | the path from noise to data | `torchebm.interpolants` |
| **Coupling** | which noise pairs with which datum | `torchebm.couplings` |
| **Objective** | how the model fits the data | `torchebm.losses` |
| **Sampler** | the dynamics that generate | `torchebm.samplers` |
| **Integrator** | how the dynamics are discretized | `torchebm.integrators` |

📚 [Documentation](https://soran-ghaderi.github.io/torchebm/) · 🧭 [Concepts](https://soran-ghaderi.github.io/torchebm/latest/concepts/) · ⚡ [Benchmarks](https://soran-ghaderi.github.io/torchebm-benchmarks/)

<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/animations/8gaussians_flow.gif" alt="Equilibrium matching transporting noise onto eight gaussians" width="700"/>
  <br>
  <em>Equilibrium matching on eight gaussians.</em>
</p>

## What's inside

### Training objectives (`torchebm.losses`)

| Objective | Idea | Inner sampling |
|---|---|---|
| `ContrastiveDivergenceLoss` | push energy down on data, up on short-run MCMC negatives drawn by any sampler; a `ReplayBuffer` gives persistent CD | yes |
| `ScoreMatchingLoss` | match the model score to the data score | no |
| `DenoisingScoreMatchingLoss` | match the score of noise-perturbed data | no |
| `SlicedScoreMatchingLoss` | estimate the Hessian trace by random projections | no |
| `FlowMatchingLoss` | regress a time-conditioned velocity onto the conditional velocity of a path | no |
| `EquilibriumMatchingLoss` | regress a time-invariant field (implicit) or the gradient of an energy (EqM-E) onto the scaled path velocity; generate by ODE integration or fixed-point iteration | no |
| `MixedFieldMatchingLoss` | one field with time input `min(t, a)`: a transport field below the threshold `a`, one time-invariant refinement field above it | no |
| `EnergyMatchingLoss` | one time-invariant energy: OT flow matching, then a contrastive term with Langevin negatives | phase two only |
| `ShortcutLoss` | a two-time model of the average velocity over a jump, trained by self-consistency of two half jumps | no |
| `MeanFlowLoss` | a two-time model of the average velocity, trained by the MeanFlow identity; one-step generation | no |
| `DriftingLoss` | a one-step generator whose samples are regressed onto stop-gradient targets moved by a drifting field, in the features of a pretrained encoder | one generator call |
| `WFlowLoss` | a one-step generator trained along the Wasserstein gradient flow of a balanced or unbalanced Sinkhorn divergence, in the features of a pretrained encoder | two generator calls |

### Samplers (`torchebm.samplers`)

| Sampler | Dynamics |
|---|---|
| `LangevinDynamics` | overdamped Langevin: steps along the score with Gaussian noise; samples the Boltzmann density of an energy |
| `HamiltonianMonteCarlo` | Hamiltonian trajectories with a symplectic integrator and a Metropolis test |
| `RiemannianManifoldHMC` | HMC on a position-dependent metric, for ill-conditioned geometry |
| `GradientDescentSampler` | noise-free steps along the model's field: descent on an energy, fixed-point iteration on a general field |
| `NesterovSampler` | the same steps with Nesterov momentum |
| `FlowSampler` | continuous-time generation: `mode="ode"` (probability flow) or `mode="sde"` (diffusion), from velocity, score, or noise predictions |
| `MixedFieldSampler` | transport up to the threshold `a`, then fixed-point iteration of the refinement field |
| `FlowMapSampler` | one or a few jumps of a flow map |

### Numerical integrators (`torchebm.integrators`)

| Family | Integrators |
|---|---|
| Explicit Runge-Kutta | `MidpointIntegrator`, `HeunIntegrator`, `Bosh3Integrator`, `RK4Integrator`, `RK438Integrator` |
| Adaptive step size | `AdaptiveHeunIntegrator`, `Dopri5Integrator`, `Dopri8Integrator` |
| Stochastic (SDE) | `EulerMaruyamaIntegrator`, `BackwardEulerMaruyamaIntegrator` (implicit) |
| Symplectic (Hamiltonian) | `LeapfrogIntegrator`, `GeneralisedLeapfrogIntegrator` (non-separable) |

### Paths and pairings (`torchebm.interpolants`, `torchebm.couplings`)

| Interpolants | Couplings |
|---|---|
| `LinearInterpolant` (flow matching) | `IndependentCoupling` (the classical pairing) |
| `CosineInterpolant` | `GreedyCoupling` (nearest unmatched) |
| `VariancePreservingInterpolant`, `VarianceExplodingInterpolant` (diffusion) | `SinkhornCoupling` (entropic OT), `ExactOTCoupling` |
| | `UnbalancedSinkhornCoupling` (per-pair weights) |

### And the rest

`DiT` presets, `MLP`, `ClassifierFreeGuidance`, `RepulsiveInteraction`, `ReplayBuffer`, `BaseTrainer`, schedulers, 2D datasets, CUDA kernels and mixed precision.

## Install

```bash
pip install torchebm
```

## Usage

Each block implements one published method. Runnable versions are in the [examples](https://soran-ghaderi.github.io/torchebm/latest/examples/).

### Equilibrium matching

<a href="https://arxiv.org/abs/2510.02300">Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models</a>, Wang & Du 2025. One time-invariant field that vanishes on the data, sampled by descending it.

<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/images/papers/equilibrium_matching_field.png" alt="Flow matching's field changes with t; equilibrium matching learns a single time-invariant field" width="820"/>
  <br>
  <em>Fig. 1 of <a href="https://arxiv.org/abs/2510.02300">Wang & Du (2025)</a>.</em>
</p>

EqM-XL/2 on ImageNet 256 latents `x1` with labels `y` at times `t`:

```python
model = dit_xl_2(input_size=32, in_channels=4, num_classes=1000, time_invariant=True)
path, loss_fn = LinearInterpolant(), EquilibriumMatchingLoss()
sampler = NesterovSampler(step_size=0.0017, momentum=0.3, lookahead_only=True,
                          prediction_type="velocity")

x_t, u_t = path(torch.randn_like(x1), x1, t)
loss = loss_fn(model(x_t, y=y), u_t, t)
samples = sampler(model, torch.randn_like(x1), n_steps=249, model_kwargs={"y": y})
```

<details>
<summary>Full setup as in the paper: VAE moments encoded once, EMA, guidance and decoding</summary>

```python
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

</details>

### Energy matching

<a href="https://arxiv.org/abs/2504.10612">Energy Matching: Unifying Flow Matching and Energy-Based Models</a>, Balcerak et al. 2025. One time-invariant energy: OT flow matching, then a contrastive term with Langevin negatives.

<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/images/papers/energy_matching_transport.png" alt="Action matching, OT flow matching, EBM and energy matching transporting eight gaussians onto two moons" width="820"/>
  <br>
  <em>Fig. 1 of <a href="https://arxiv.org/abs/2504.10612">Balcerak et al. (2025)</a>.</em>
</p>

```python
import torch
from torchebm.core import TemperatureScheduler
from torchebm.couplings import SinkhornCoupling
from torchebm.datasets import TwoMoonsDataset
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import EnergyMatchingLoss
from torchebm.models import MLP
from torchebm.samplers import LangevinDynamics
from torchebm.utils import energy_matching_inputs

device = "cuda" if torch.cuda.is_available() else "cpu"
data = TwoMoonsDataset(n_samples=8000, noise=0.05, device=device)
model = MLP(in_dim=2, conditioning=None, prediction_type="energy").to(device)
coupling, path = SinkhornCoupling(reg=0.01), LinearInterpolant()
loss_fn = EnergyMatchingLoss(lambda_cd=2.0)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
temperature = TemperatureScheduler(epsilon_max=0.15, n_steps=200)
sweep = LangevinDynamics(step_size=0.01, noise_scale=temperature)
hold = LangevinDynamics(step_size=0.01, noise_scale=temperature.epsilon_max**0.5)

for step in range(22_000):
    x1 = data.get_batch(128)
    x0, x1 = coupling(torch.randn_like(x1), x1)
    inputs = energy_matching_inputs(
        model, x0, x1, interpolant=path,
        samplers=(sweep, hold) if step >= 20_000 else None,
    )
    loss = loss_fn(*inputs)
    optimizer.zero_grad(); loss.backward(); optimizer.step()

samples = sweep(model, torch.randn(4000, 2, device=device), n_steps=200)
```

### Flow matching

<a href="https://arxiv.org/abs/2210.02747">Flow Matching for Generative Modeling</a>, Lipman et al. 2023. Regress a time-conditioned velocity field onto the conditional velocity of a probability path.

<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/images/papers/flow_matching_diffusion_vs_ot.png" alt="Diffusion path conditional score field versus optimal-transport path conditional vector field" width="820"/>
  <br>
  <em>Fig. 2 of <a href="https://arxiv.org/abs/2210.02747">Lipman et al. (2023)</a>.</em>
</p>

```python
import torch
from torchebm.datasets import TwoMoonsDataset
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import FlowMatchingLoss
from torchebm.models import MLP
from torchebm.samplers import FlowSampler

device = "cuda" if torch.cuda.is_available() else "cpu"
data = TwoMoonsDataset(n_samples=4000, noise=0.05, device=device)
model = MLP(in_dim=2).to(device)
path, loss_fn = LinearInterpolant(), FlowMatchingLoss()

x1 = data.get_batch(256)
x0 = torch.randn_like(x1)
t = torch.rand(len(x1), device=device)
x_t, u_t = path(x0, x1, t)
loss = loss_fn(model(x_t, t), u_t)

sampler = FlowSampler(interpolant="linear", integrator="heun")
samples = sampler(model, torch.randn(1000, 2, device=device), n_steps=50)
```

For score-based diffusion (<a href="https://arxiv.org/abs/2011.13456">Song et al. 2021</a>), train a separate model to predict noise on the variance-preserving path. Then use the SDE preset:

<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/images/papers/score_sde_forward_reverse.png" alt="Forward SDE to a prior, reverse SDE and probability flow ODE back to data" width="820"/>
  <br>
  <em>Fig. 2 of <a href="https://arxiv.org/abs/2011.13456">Song et al. (2021)</a>.</em>
</p>

```python
from torchebm.samplers import SDESampler

noise_model = MLP(in_dim=2, prediction_type="epsilon").to(device)
# Train noise_model or load its weights before sampling.
sampler = SDESampler(interpolant="vp", prediction_type="epsilon")
samples = sampler(noise_model, torch.randn(1000, 2, device=device), n_steps=250)
```

### Optimal-transport couplings

<a href="https://arxiv.org/abs/2302.00482">Improving and generalizing flow-based generative models with minibatch optimal transport</a>, Tong et al. 2024. Minibatch OT pairing straightens the flow.

<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/images/papers/flow_matching_probability_paths.png" alt="Flow matching, conditional flow matching and OT conditional flow matching probability paths" width="820"/>
  <br>
  <em>Fig. 1 of <a href="https://arxiv.org/abs/2302.00482">Tong et al. (2024)</a>.</em>
</p>

```python
from torchebm.couplings import SinkhornCoupling, ExactOTCoupling

coupling = SinkhornCoupling(reg=0.05)
x0, x1 = coupling(x0, x1)
```

### Rectified flow

<a href="https://arxiv.org/abs/2209.03003">Flow Straight and Fast</a>, Liu et al. 2023. Retrain on the flow's own (noise, sample) pairs for straight, few-step paths.

<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/images/papers/rectified_flow_straightening.png" alt="Linear interpolation crosses; the rectified flow induced by its own pairs is straight" width="820"/>
  <br>
  <em>Fig. 2 of <a href="https://arxiv.org/abs/2209.03003">Liu et al. (2023)</a>.</em>
</p>

```python
x0 = torch.randn(256, 2, device=device)
x1 = FlowSampler(integrator="heun")(model, x0, n_steps=50)
```

### Contrastive divergence

<a href="https://www.cs.toronto.edu/~hinton/absps/tr00-004.pdf">Training products of experts by minimizing contrastive divergence</a>, Hinton 2002, with the deep-EBM training setup of <a href="https://arxiv.org/abs/1903.08689">Du & Mordatch 2019</a>. Lowers the energy of data and raises it on short-run MCMC negatives.

<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/images/papers/contrastive_divergence_replay_buffer.png" alt="Replay buffer, Langevin negatives, and the CD objective" width="520"/>
  <br>
  <em>Fig. 1 of <a href="https://arxiv.org/abs/1903.08689">Du & Mordatch (2019)</a>.</em>
</p>

```python
import torch
from torchebm.datasets import TwoMoonsDataset
from torchebm.losses import ContrastiveDivergenceLoss
from torchebm.models import MLP
from torchebm.samplers import LangevinDynamics

device = "cuda" if torch.cuda.is_available() else "cpu"
data = TwoMoonsDataset(n_samples=3000, noise=0.05, device=device)
model = MLP(in_dim=2, hidden_dim=128, depth=1, conditioning=None, prediction_type="energy").to(device)
sampler = LangevinDynamics(step_size=0.1, noise_scale=1.0)
loss_fn = ContrastiveDivergenceLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for _ in range(1000):
    batch = data.get_batch(256)
    negatives = sampler(model, batch, n_steps=10)
    loss = loss_fn(model(batch), model(negatives))
    optimizer.zero_grad(); loss.backward(); optimizer.step()
```

Persistent CD (<a href="https://www.cs.toronto.edu/~tijmen/pcd/pcd.pdf">Tieleman 2008</a>) keeps the chains in a replay buffer:

```python
from torchebm.utils import ReplayBuffer

buffer = ReplayBuffer(capacity=8192, sample_shape=(2,), device=device)
negatives = sampler(model, buffer.sample(256), n_steps=10)
buffer.add(negatives)
```

### Score matching

<a href="https://jmlr.org/papers/v6/hyvarinen05a.html">Estimation of non-normalized statistical models by score matching</a>, Hyvärinen 2005, with denoising (<a href="https://www.iro.umontreal.ca/~vincentp/Publications/smdae_techreport.pdf">Vincent 2011</a>) and sliced (<a href="https://arxiv.org/abs/1905.07088">Song et al. 2019</a>) variants.

```python
import torch
from torchebm.datasets import TwoMoonsDataset
from torchebm.losses import DenoisingScoreMatchingLoss
from torchebm.models import MLP, energy_gradient

device = "cuda" if torch.cuda.is_available() else "cpu"
data = TwoMoonsDataset(n_samples=3000, noise=0.05, device=device)
energy_model = MLP(in_dim=2, conditioning=None, prediction_type="energy").to(device)
x = data.get_batch(256)
noise = torch.randn_like(x)
noisy = (x + 0.1 * noise).requires_grad_()
score = -energy_gradient(energy_model(noisy), noisy, create_graph=True)
loss = DenoisingScoreMatchingLoss()(score, -noise / 0.1)
```

### Sampling a trained energy model

<p align="center">
  <img src="https://raw.githubusercontent.com/soran-ghaderi/torchebm/master/docs/assets/animations/ebm_training_animation.gif" alt="An energy landscape being learned from data"/>
  <br>
  <em>An energy landscape learning to place its low-energy basins on the data.</em>
</p>

Use the scalar `MLP` trained with [contrastive divergence](#contrastive-divergence) above. Each row of the initial noise starts a separate chain.

```python
import torch
from torchebm.samplers import LangevinDynamics

model.eval()
sampler = LangevinDynamics(step_size=0.02, noise_scale=1.0)

samples = sampler(model, torch.randn(10_000, 2, device=device), n_steps=500)
```

### Hamiltonian Monte Carlo

<a href="https://arxiv.org/abs/1206.1901">MCMC using Hamiltonian dynamics</a>, Neal 2011.

```python
from torchebm.samplers import HamiltonianMonteCarlo

sampler = HamiltonianMonteCarlo(step_size=0.1, n_leapfrog_steps=10)
samples = sampler(model, torch.randn(1000, 2, device=device), n_steps=500)
```

### Riemannian manifold HMC

<a href="https://rss.onlinelibrary.wiley.com/doi/10.1111/j.1467-9868.2010.00765.x">Riemann manifold Langevin and Hamiltonian Monte Carlo</a>, Girolami & Calderhead 2011. `metric_fn` maps `(b, d)` points to `(b, d, d)` SPD matrices.

```python
from torchebm.samplers import RiemannianManifoldHMC

def metric_fn(x):
    scale = 1.0 + x.pow(2).sum(-1)[:, None, None]
    return torch.eye(2, device=x.device).expand(x.shape[0], 2, 2) * scale

sampler = RiemannianManifoldHMC(metric_fn=metric_fn, step_size=0.05, n_leapfrog_steps=5)
samples = sampler(model, torch.randn(1000, 2, device=device), n_steps=200)
```

## Examples

Browse the [examples on GitHub](https://github.com/soran-ghaderi/torchebm/tree/master/examples) or [read the walkthroughs](https://soran-ghaderi.github.io/torchebm/latest/examples/). CI smoke-tests the first three tiers.

| Tier | Covers |
|---|---|
| [`20-training/`](https://github.com/soran-ghaderi/torchebm/tree/master/examples/20-training) | training models on data: CD, score matching, equilibrium, mixed-field, energy and flow matching, couplings, flow maps and one-step generators |
| [`00-foundations/`](https://github.com/soran-ghaderi/torchebm/tree/master/examples/00-foundations) | energies, datasets, schedulers and interpolants |
| [`10-sampling/`](https://github.com/soran-ghaderi/torchebm/tree/master/examples/10-sampling) | sampling fixed, known targets: MCMC, parallel chains, integrators and flows |
| [`90-showcase/`](https://github.com/soran-ghaderi/torchebm/tree/master/examples/90-showcase) | see Langevin sampling draw a logo and compare how numerical solvers trace a path |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Developer Guide](https://soran-ghaderi.github.io/torchebm/latest/developer_guide/).

## Trained with TorchEBM

| Year | Paper | |
|---|---|---|
| 2026 | **Mixed-Field Matching** | Preprint soon |

Used TorchEBM in your research? [Share your paper](https://github.com/soran-ghaderi/torchebm/discussions/new?category=show-and-tell) in GitHub Discussions and we may add it to this list.

## Citation

If TorchEBM helps your research, please ⭐️ the repository and cite it:

```bibtex
@misc{ghaderi2024torchebm,
  author       = {Ghaderi, Soran},
  title        = {{TorchEBM}: A Composable {PyTorch} Library for Energy-Based and Transport-Based Generative Modeling},
  year         = {2024},
  howpublished = {\url{https://github.com/soran-ghaderi/torchebm}},
  doi          = {10.5281/zenodo.22146744},
}
```

## Changelog

See [CHANGELOG](https://github.com/soran-ghaderi/torchebm/blob/master/CHANGELOG.md) for version history.

## License

MIT License. See [LICENSE](https://github.com/soran-ghaderi/torchebm/blob/master/LICENSE) for details.

## Research collaboration

Interested in research on energy-based, flow or diffusion models? Reach out.
