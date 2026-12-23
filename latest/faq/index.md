# Frequently Asked Questions

## What is TorchEBM?

TorchEBM is a PyTorch library for training and sampling generative models, including energy-based models (EBMs), diffusion models, flows and one-step generators. The training loop stays in PyTorch. You can change how noise and data are paired, for example, while keeping the network, loss and sampler fixed.

The [Two Moons example](<https://soran-ghaderi.github.io/torchebm/latest/getting_started/index.md>) shows the training and sampling code for both flow matching and contrastive divergence.

## Which kinds of models does TorchEBM support?

The distinction that matters for sampling is what the network predicts.

- **Energy.** The model returns one scalar per sample. Langevin dynamics and Hamiltonian Monte Carlo (HMC) use its gradient with respect to the input.
- **Vector field.** The model predicts a velocity, score or noise estimate. `FlowSampler` uses `prediction_type` and the interpolant to interpret that output.
- **Flow map.** A model such as MeanFlow predicts an average velocity over a time interval. `FlowMapSampler` can cover the interval in one or more steps.
- **Direct generator.** A model trained with [Drifting](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/08-one-step-generators/01-drifting-2d/index.md>) maps noise to a sample in one forward pass.

## Can I use my own PyTorch model?

Yes. For flow matching, a velocity network can be an ordinary `nn.Module`. It takes `x` and `t` and returns a tensor with the same shape as `x`. The [ODE sampling example](<https://soran-ghaderi.github.io/torchebm/latest/examples/10-sampling/03-flow/01-flow-sampler-ode/index.md>) shows the interface with a known velocity field.

For a new model, check the output shape on a batch of one. An unrestricted `squeeze()` can silently remove the batch dimension.

## How does it relate to diffusers, torchdiffeq, or POT?

Hugging Face Diffusers provides pipelines for pretrained generative models. TorchEBM is useful when the experiment concerns the method itself, such as how changing the training objective affects one-step generation.

`torchdiffeq` provides ODE solvers and POT provides optimal transport algorithms. TorchEBM has its own [integrators](<https://soran-ghaderi.github.io/torchebm/latest/concepts/sampling/index.md#integrators>) and [couplings](<https://soran-ghaderi.github.io/torchebm/latest/concepts/training/index.md#couplings>). You can compare independent pairing, Sinkhorn and exact optimal transport on the [same minibatch](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/05-couplings/01-coupling-comparison/index.md>) without installing either package.

## Which training objective should I use?

For a new dataset, flow matching with a linear interpolant gives a useful baseline. The velocity target is simply the difference between a data point and its paired noise sample. If the experiment requires an energy or a specific sampling budget, that changes the choice.

| Goal | Objective | What to check |
| --- | --- | --- |
| Learn a velocity field | [Flow matching](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/06-flow-matching/01-flow-matching-2d/index.md>) | Sensitivity to the number of solver steps |
| Fit an energy with MCMC negatives | [Contrastive divergence](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/01-mcmc-losses/01-cd-k/index.md>) | Where the negative chains start and how far they move |
| Fit a score without MCMC during training | [Denoising score matching](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/02-score-matching/01-denoising-score-matching/index.md>) | How much structure survives the added noise |
| Learn a time-independent field or energy | [Equilibrium matching](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/03-equilibrium-matching/01-equilibrium-matching-2d/index.md>) | Sample spread after repeated updates |
| Combine transport and refinement | [Mixed-field matching](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/09-mixed-field-matching/01-mixed-field-matching-2d/index.md>) | Mode frequencies as well as distance to the data |
| Use one energy for transport and sampling | [Energy matching](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/04-energy-matching/01-energy-matching-2d/index.md>) | The temperature schedule during sampling |

See [Training](<https://soran-ghaderi.github.io/torchebm/latest/concepts/training/index.md>) for the objectives and available losses.

## Which models can generate samples in one step?

[MeanFlow](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/07-flow-maps/02-meanflow-2d/index.md>) and [shortcut models](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/07-flow-maps/01-shortcut-2d/index.md>) let you vary the number of sampling steps with the same checkpoint. [Drifting](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/08-one-step-generators/01-drifting-2d/index.md>) and [W-Flow](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/08-one-step-generators/02-w-flow-2d/index.md>) train a generator that maps noise directly to data.

On Two Moons, the median distance to a training point can be small even when one moon is missing. On a Gaussian mixture, compare the fraction of samples in each mode with its target probability. This catches failures that a distance metric alone can miss.

## How do samplers and integrators compose?

The sampler defines the dynamics. The integrator advances them numerically. For a trained velocity model, `ODESampler(integrator="heun")` and `ODESampler(integrator="rk4")` use the same field with different update rules. `SDESampler` also includes a stochastic term.

When comparing solvers, fix the checkpoint and initial noise, then match the number of function evaluations (NFE). For a standard velocity ODE, ten Heun steps and five classical RK4 steps each cost twenty model evaluations. [Integrator comparison](<https://soran-ghaderi.github.io/torchebm/latest/examples/10-sampling/02-integrators/01-integrator-comparison/index.md>) isolates numerical error using a system with an exact solution.

## Why do I see deprecation warnings?

`TimeConditionedMLP` is an alias for `torchebm.models.MLP`. Existing weights and constructor arguments still work. Use `conditioning=None` for a plain MLP. For pairwise repulsion, replace `InteractionModel` with `RepulsiveInteraction`.

If a warning mentions a model-bound sampler, pass the model when you call the sampler, as in `sampler(model, x, n_steps=50)`. For model-bound losses, compute the predictions in the training loop and pass them to the loss. The [training examples](<https://soran-ghaderi.github.io/torchebm/latest/examples/20-training/index.md>) show the current calls.

| Deprecated | Use instead | Removed in |
| --- | --- | --- |
| BaseModel.gradient | model(x) with prediction\_type='score', which returns -gradient | 0.12.0 |
| ContrastiveDivergenceTrainer | BaseTrainer(model, optimizer, ContrastiveDivergenceLoss(), sampler=..., buffer=...) | 0.12.0 |
| ReflowCoupling | x1 = sampler(model, x0, n\_steps=...) in the training loop | 0.12.0 |
| ContrastiveDivergence | ContrastiveDivergenceLoss on the energies of data and sampled negatives | 0.12.0 |
| model-bound EnergyMatchingLoss | EnergyMatchingLoss() on model outputs | 0.12.0 |
| EquilibriumMatchingLoss ct\_multiplier | target\_multiplier | 0.12.0 |
| model-bound EquilibriumMatchingLoss | EquilibriumMatchingLoss() on model outputs | 0.12.0 |
| model-bound FlowMatchingLoss | FlowMatchingLoss() on model outputs | 0.12.0 |
| DenoisingScoreMatching | DenoisingScoreMatchingLoss on the model's score at the perturbed input | 0.12.0 |
| ScoreMatching | ScoreMatchingLoss on the model's score and its divergence | 0.12.0 |
| SlicedScoreMatching | SlicedScoreMatchingLoss on the model's score at tiled inputs | 0.12.0 |
| TimeConditionedMLP | torchebm.models.MLP |  |
| EqMEnergy | the field passed to GradientDescentSampler or NesterovSampler with prediction\_type='velocity' | 0.12.0 |
| InteractionModel | torchebm.models.RepulsiveInteraction |  |
| model-bound FlowSampler | FlowSampler(prediction\_type=...)(model, x, n\_steps=...) | 0.12.0 |
| model-bound optimization samplers | sampler(model, x, n\_steps=...) | 0.12.0 |
| model-bound HMC samplers | sampler(model, x, n\_steps=...) | 0.12.0 |
| model-bound LangevinDynamics | LangevinDynamics(...)(model, x, n\_steps=...) | 0.12.0 |
| EMA | torch.optim.swa\_utils.AveragedModel(model, multi\_avg\_fn=get\_ema\_multi\_avg\_fn(decay)) | 0.12.0 |

## How do I define a custom energy?

Subclass `BaseModel` and implement a differentiable `forward(x)` that returns one scalar per sample. For an input of shape `(N, d)`, the energy has shape `(N,)`. Set `prediction_type=("energy", "score")` to also return the negative input gradient, which has the same shape as `x`.

Check the sign before running a chain. For the [ring energy](<https://soran-ghaderi.github.io/torchebm/latest/examples/00-foundations/01-energy/02-custom-energy/index.md>), the score should point towards the ring from either side.

## Do I need a GPU?

No. The [getting started examples](<https://soran-ghaderi.github.io/torchebm/latest/getting_started/index.md>) run on CPU. For larger models or many parallel chains, put the model and initial samples on the same CUDA device. Each row of the input batch represents one chain, so you can [run many chains together](<https://soran-ghaderi.github.io/torchebm/latest/examples/10-sampling/01-mcmc/03-parallel-chains/index.md>).

## Why do my Langevin samples diverge or collapse?

If the energy grows rapidly or becomes non-finite, check the sign of the drift and reduce `step_size`. The drift should point towards lower energy. A step that works in a broad basin can overshoot in a narrow one.

If chains settle near the same minimum, inspect `noise_scale` and compare trajectories from different initial points. With very little noise, the updates behave much like gradient descent. A balanced final histogram can still hide chains that never crossed between modes.

A useful check is the [correlated Gaussian](<https://soran-ghaderi.github.io/torchebm/latest/examples/10-sampling/01-mcmc/01-langevin-101/index.md>). Its mean and marginal variances already match the initial noise. The off-diagonal covariance has to move from near zero towards 0.8.

## How are the examples kept correct?

`pytest -m examples tests/examples` runs the example scripts with `TORCHEBM_SMOKE=1` to shorten training and sampling. The animation demos are excluded. A passing smoke test checks that the script runs. Use the full training schedule to assess sample quality.

## Where do benchmarks live?

The [benchmark dashboard](<https://soran-ghaderi.github.io/torchebm-benchmarks/>) lists results by component. For a local comparison, keep the hardware, precision and batch size fixed. The [performance guide](<https://soran-ghaderi.github.io/torchebm/latest/developer_guide/performance/index.md>) shows how to save a baseline and compare runs.

## What is on the roadmap?

Planned work includes Schrödinger bridges and support for discrete and manifold-valued data. The [design table](<https://soran-ghaderi.github.io/torchebm/latest/concepts/index.md#design-choices>) marks planned features in italics.

## How do I cite TorchEBM?

Copy the [BibTeX entry](<https://soran-ghaderi.github.io/torchebm/latest/index.md#citation>) or use **Cite this repository** on GitHub for BibTeX or APA. Include the version used in your experiments.

## How do I contribute?

The [developer guide](<https://soran-ghaderi.github.io/torchebm/latest/developer_guide/index.md>) covers setup and tests. For a new method, a small [runnable example](<https://soran-ghaderi.github.io/torchebm/latest/developer_guide/code_guidelines/index.md#examples>) with a known target makes the implementation easier to check. For a bug, [open an issue](<https://github.com/soran-ghaderi/torchebm/issues>) with the smallest script that reproduces it.
