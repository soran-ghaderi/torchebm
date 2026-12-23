# `torchebm.core`

Base classes, analytic energies, schedulers and training utilities.

Modules:

| Name | Description |
| --- | --- |
| `base_coupling` | Base classes for couplings between source and target samples. |
| `base_integrator` |  |
| `base_interpolant` | Base class for interpolant schedules. |
| `base_loss` | Base Loss Classes for Energy-Based Models |
| `base_model` |  |
| `base_module` | Base `nn.Module` for TorchEBM components. |
| `base_sampler` |  |
| `base_scheduler` | Parameter schedulers for MCMC samplers and optimization algorithms. |
| `base_trainer` |  |
| `schedulable` | Schedulable mixin: uniform parameter scheduling for `nn.Module` subtrees. |

## `AckleyModel`

Bases: `AnalyticModel`

Energy-based model for the Ackley function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `a` | `float` | The `a` parameter of the Ackley function. | `20.0` |
| `b` | `float` | The `b` parameter of the Ackley function. | `0.2` |
| `c` | `float` | The `c` parameter of the Ackley function. | `2 * pi` |

## `AnalyticModel`

Bases: `BaseModel`

Energy with a closed-form score.

Subclasses implement `_energy` and `_score`; `forward` returns the output selected by `prediction_type` (the energy, the score, or both) without autograd, so the call is the plain module call rather than the differentiating `BaseModel.__call__`. A 1-D input is a batch of one. This is the pattern for potentials with analytic forces:

Python

```python
class Harmonic(AnalyticModel):
    def _energy(self, x):
        return 0.5 * x.square().sum(dim=-1)

    def _score(self, x):
        return -x

score = Harmonic(prediction_type="score")(x)
```

### `forward(x)`

Return the energy, the score, or `(energy, score)` per `prediction_type`.

## `BaseContrastiveDivergence`

Bases: `BaseLoss`

Abstract base class for Contrastive Divergence (CD) based loss functions.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `model` | `BaseModel` | The energy-based model to be trained. | *required* |
| `sampler` | `BaseSampler` | The MCMC sampler for generating negative samples. | *required* |
| `k_steps` | `int` | The number of MCMC steps to perform for each update. | `1` |
| `persistent` | `bool` | If `True`, uses a replay buffer for Persistent CD (PCD). | `False` |
| `buffer_size` | `int` | The size of the replay buffer for PCD. | `100` |
| `new_sample_ratio` | `float` | The ratio of new random samples to introduce into the MCMC chain. | `0.0` |
| `init_steps` | `int` | The number of MCMC steps to run when initializing new chain elements. | `0` |
| `dtype` | `dtype` | Data type for computations. | `float32` |
| `device` | `Optional[Union[str, device]]` | Device for computations. | `None` |

Distributed runs keep the replay buffer rank-local by design: each rank holds independent persistent chains, so the world size multiplies chain diversity, and no default path issues a collective. Chains are exchanged only through an explicit `mix_buffer_across_ranks` call.

Checkpointing: `replay_buffer` and `buffer_ptr` are registered buffers and enter `state_dict()` once the buffer exists. The buffer is registered lazily as None, so a fresh instance must call `initialize_buffer` (same data shape) before `load_state_dict` on a checkpoint that contains a buffer. Rank-local buffers hold different chains on every rank: save one file per rank, for example `torch.save(loss.state_dict(), f"loss_rank{rank}.pt")`, and restore with the same world size. Do not put this state into a `torch.distributed.checkpoint` state dict; its planner deduplicates non-sharded tensors as replicated, which silently keeps rank 0's chains only. When the loss's `model` is itself sharded, the full `loss.state_dict()` contains its DTensor parameters: save those through `torch.distributed.checkpoint` on the model instead, and keep only the buffer entries (`replay_buffer`, `buffer_ptr`) in the rank-local file, restoring them with `load_state_dict(..., strict=False)` after `initialize_buffer`. Re-initializing from noise instead of restoring is an acceptable fallback; chains re-warm within a few hundred steps.

### `__repr__()`

Return a string representation of the loss function.

### `__str__()`

Return a string representation of the loss function.

### `compute_loss(x, pred_x, *args, **kwargs)`

Computes the contrastive divergence loss from positive and negative samples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Real data samples (positive samples). | *required* |
| `pred_x` | `Tensor` | Generated negative samples. | *required* |
| `*args` |  | Additional positional arguments. | `()` |
| `**kwargs` |  | Additional keyword arguments. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: The contrastive divergence loss. |

### `forward(x, *args, **kwargs)`

Computes the CD loss given real data samples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Real data samples (positive samples). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tuple[Tensor, Tensor]` | Tuple\[torch.Tensor, torch.Tensor\]: - The contrastive divergence loss. - The generated negative samples. |

### `get_negative_samples(x, batch_size, data_shape, generator=None)`

Gets negative samples using the replay buffer strategy.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` |  | (Unused) The input data tensor. | *required* |
| `batch_size` | `int` | The number of samples to generate. | *required* |
| `data_shape` | `Tuple[int, ...]` | The shape of the data samples (excluding batch size). | *required* |
| `generator` | `Optional[Generator]` | RNG for the noise and buffer index draws; the global RNG when `None`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: Negative samples. |

### `get_start_points(x, generator=None)`

Gets the starting points for the MCMC sampler.

For standard CD, this is the input data. For PCD, it's samples from the replay buffer.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | The input data batch. | *required* |
| `generator` | `Optional[Generator]` | RNG for buffer index draws and exploration noise (PCD only); the global RNG when `None`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: The tensor of starting points for the sampler. |

### `initialize_buffer(data_shape_no_batch, buffer_chunk_size=1024, init_noise_scale=0.01, generator=None)`

Initializes the replay buffer with random noise for PCD.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data_shape_no_batch` | `Tuple[int, ...]` | The shape of the data excluding the batch dimension. | *required* |
| `buffer_chunk_size` | `int` | The size of chunks to process during initialization. | `1024` |
| `init_noise_scale` | `float` | The scale of the initial noise. | `0.01` |
| `generator` | `Optional[Generator]` | RNG for the noise and the warm-up chains; the global RNG when `None`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: The initialized replay buffer. |

### `mix_buffer_across_ranks(process_group=None, generator=None)`

Redistribute the replay-buffer chains uniformly across ranks.

Gathers every rank's buffer, applies one permutation shared by all ranks, and keeps this rank's shard: the pooled chains are re-dealt with no chain duplicated or lost. The permutation is drawn on rank 0 (from `generator` there, the global CPU RNG otherwise) and broadcast, so per-rank generators cannot desynchronize the shuffle.

This is a collective: every rank in the group must call it together, outside `forward`, at whatever cadence suits the run. It costs one all\_gather of the full buffer (transiently the world size times the buffer memory) plus a small broadcast, and requires equal `buffer_size` on every rank. The FIFO pointer is left unchanged; after a uniform shuffle every overwrite position is equally valid. No-op in single-process runs.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `process_group` | `Optional[ProcessGroup]` | Group to mix over; the default group when None. | `None` |
| `generator` | `Optional[Generator]` | CPU generator for the shared permutation; significant on rank 0 only. | `None` |

Raises:

| Type | Description |
| --- | --- |
| `RuntimeError` | If the loss is not persistent or the buffer is not initialized. |

### `update_buffer(samples)`

Updates the replay buffer with new samples using a FIFO strategy.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `samples` | `Tensor` | New samples to add to the buffer. | *required* |

## `BaseCostCoupling`

Bases: `BaseCoupling`

Family base for couplings that pair minibatches by minimizing a cost.

This implements the shared pipeline once as a template method and asks concretes for a single piece, the assignment solver, playing the role Butcher tableaus play for `BaseRungeKuttaIntegrator`. `couple`:

1. runs under `torch.no_grad()`,
2. validates that a target batch exists and batch sizes match,
3. passes a single-sample batch through unchanged,
4. builds a pairwise cost matrix via `compute_cost` (overridable), and
5. delegates pairing to the abstract `_solve` on its transpose.

`x1` order and marginal are always preserved; only `x0` is reindexed, so conditioning aligned with `x1` (class labels, prompts) stays aligned. Subclasses supply `_solve`; they may also override `compute_cost` for a non-Euclidean or conditioning-aware ground cost. Weighted cost variants (unbalanced OT) override `couple` itself, reusing `compute_cost`, to attach per-pair `weights` to the result.

Constructed with a `process_group`, steps 4-5 instead run on the all\_gathered pooled batches of every rank and each rank keeps its own targets (see `_couple_global`). Solvers opt in via the `_supports_process_group` class flag; the others reject the argument at construction. `None` (the default) never issues a collective.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `process_group` | `Optional[ProcessGroup]` | Group to couple globally over; None couples the local batch only. Only solvers with `_supports_process_group` accept a group. | `None` |
| `conditional` | `bool` | Pair only samples with equal class labels `y`, passed as conditioning on every call: per-class OT in a single solve. Each source takes the label of the target at its index, so the source distribution within every class is unchanged. | `False` |

### `compute_cost(x0, x1, **kwargs)`

Pairwise ground-cost matrix between source and target samples.

The default is the max-normalized squared Euclidean cost on flattened samples:

\\\[ C\_{ij} = \\frac{\\|x\_0^{(i)} - x\_1^{(j)}\\|^2}{\\max\_{kl} C\_{kl}} \\\]

With `conditional`, source \\(i\\) takes the label \\(y\_i\\) and pairs across labels are priced out:

\\\[ C\_{ij} = n + 1 \\quad \\text{if } y\_i \\neq y\_j \\\]

which exceeds the cost of any within-class matching (at most \\(n\\)), so every solver pairs within classes: the label-preserving limit of conditional OT (Chemseddine et al., 2024; Kerrigan et al., 2024).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x0` | `Tensor` | Source samples of shape (batch\_size, ...). | *required* |
| `x1` | `Tensor` | Target samples of shape (batch\_size, ...). | *required* |
| `**kwargs` | `Any` | Optional conditioning; with `conditional`, the class labels `y` of shape (batch\_size, ...). | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | Cost matrix of shape (batch\_size, batch\_size). |

## `BaseCoupling`

Bases: `ABC`

Abstract base class for couplings.

A coupling is a rule that pairs a batch of source samples \\(x\_0\\) (typically noise) with target samples \\(x\_1\\) (data) before interpolation. Depending on the family it may **reorder** or **resample** the source batch against an incoming target batch (independent, minibatch OT), **transform** the target (equivariant alignment, closed-form maps), or **generate** it from the source (model-induced couplings such as reflow and DSBM, where \\(x\_1 = \\Phi(x\_0)\\)).

Couplings are computed under `torch.no_grad()` and never propagate gradients. Equal batch sizes are not enforced at this level; families that require them call the `_check_batch` helper (all cost-based couplings do), and families that require a target batch call `_require_x1`.

Two extension channels keep this contract closed against future families:

- **Conditioning in:** `couple`/`__call__` accept `**kwargs` (class labels, prompts, geometry) that conditional and structure-aware couplings consume; unconditional couplings ignore them.
- **Extras out:** results are `CouplingResult` objects that unpack as the `(x0, x1)` pair while carrying optional extras as attributes (per-pair `weights` for unbalanced/reweighted OT today; more may be appended without breaking any consumer).

Subclasses must implement `couple`. Cost-based couplings should instead subclass `BaseCostCoupling`, which supplies the template and asks only for a solver; model-induced couplings subclass `BaseModelCoupling`.

### `couple(x0, x1=None, *, generator=None, **kwargs)`

Pair source and target samples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x0` | `Tensor` | Source samples of shape (batch\_size, ...). | *required* |
| `x1` | `Optional[Tensor]` | Target samples of shape (batch\_size, ...). Optional at this level: generate-family couplings produce the target from the source and ignore (or do not need) an incoming batch; pairing families require it via `_require_x1`. | `None` |
| `generator` | `Optional[Generator]` | RNG for stochastic couplings (entropic plans draw a source index per target); the global RNG when `None`. Deterministic families ignore it. | `None` |
| `**kwargs` | `Any` | Optional conditioning forwarded by the caller; ignored by unconditional couplings. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `CouplingResult` | A `CouplingResult` that unpacks as the aligned pair |
| `CouplingResult` | `(x0, x1)`; weighted couplings also set its `weights`. |

## `BaseIntegrator`

Bases: `TorchEBMModule`, `ABC`

Abstract integrator that advances a sampler state according to dynamics.

The integrator operates on a generic state dict to remain reusable across samplers (e.g., Langevin uses only position `x`, HMC uses position `x` and momentum `p`).

Methods follow PyTorch conventions and inherit `device`/`dtype` from `TorchEBMModule`.

### `integrate(state, step_size, n_steps, *args, **kwargs)`

Advance the dynamical state by `n_steps` integrator applications.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `state` | `Dict[str, Tensor]` | Mapping containing required tensors (e.g., {'x': ..., 'p': ...}). | *required* |
| `step_size` | `Tensor` | Step size for the integration. | *required* |
| `n_steps` | `int` | The number of integration steps to perform. | *required* |
| `*args` |  | Additional positional arguments specific to the integrator. | `()` |
| `**kwargs` |  | Additional keyword arguments specific to the integrator. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Dict[str, Tensor]` | Updated state dict with the same keys as the input `state`. |

### `step(state, step_size, *args, **kwargs)`

Advance the dynamical state by one integrator application.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `state` | `Dict[str, Tensor]` | Mapping containing required tensors (e.g., {'x': ..., 'p': ...}). | *required* |
| `step_size` | `Tensor` | Step size for the integration. | *required* |
| `*args` |  | Additional positional arguments specific to the integrator. | `()` |
| `**kwargs` |  | Additional keyword arguments specific to the integrator. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Dict[str, Tensor]` | Updated state dict with the same keys as the input `state`. |

## `BaseInterpolant`

Bases: `ABC`

Abstract base class for stochastic interpolants.

An interpolant defines a conditional probability path between a source distribution (typically Gaussian noise) and a target distribution (data).

The interpolation is parameterized as:

\\\[ x\_t = \\alpha(t) x\_1 + \\sigma(t) x\_0 \\\]

where \\(x\_0 \\sim \\mathcal{N}(0, I)\\) and \\(x\_1 \\sim p\_{\\text{data}}\\).

Subclasses must implement `compute_alpha_t` and `compute_sigma_t`.

Calling the interpolant returns `(x_t, target)`, with the regression target selected by `prediction_type`:

- `"velocity"` (default): \\(\\dot x\_t\\), the time derivative of the path.
- `"epsilon"`: the source sample \\(x\_0\\).
- `"sample"`: the data sample \\(x\_1\\).

Non-affine paths (curved, learned, or on a manifold) override `interpolate` to return \\((x\_t, \\dot x\_t)\\), for example from one `torch.func.jvp` over \\(t\\); every prediction type follows from it.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `prediction_type` | `str` | Regression target returned by the call; keyword-only. | `'velocity'` |

### `__call__(x0, x1, t)`

Sample the path at `t` and return the regression target.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x0` | `Tensor` | Source samples of shape (batch\_size, ...). | *required* |
| `x1` | `Tensor` | Data samples of shape (batch\_size, ...). | *required* |
| `t` | `Tensor` | Time values of shape (batch\_size,). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tuple[Tensor, Tensor]` | Tuple `(x_t, target)` with `target` selected by `prediction_type`. |

### `compute_alpha_t(t)`

Compute the data coefficient \\(\\alpha(t)\\) and its time derivative.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `t` | `Tensor` | Time tensor of shape (batch\_size, ...). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tuple[Tensor, Tensor]` | Tuple of (\\(\\alpha(t)\\), \\(\\dot{\\alpha}(t)\\)). |

### `compute_d_alpha_alpha_ratio_t(t)`

Compute the ratio \\(\\dot{\\alpha}(t) / \\alpha(t)\\) for numerical stability.

This method can be overridden for better numerical precision.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `t` | `Tensor` | Time tensor. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | The ratio tensor. |

### `compute_diffusion(x, t, form='SBDM', norm=1.0)`

Compute diffusion coefficient for SDE sampling.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Current state of shape (batch\_size, ...). | *required* |
| `t` | `Tensor` | Time values of shape (batch\_size,). | *required* |
| `form` | `str` | Diffusion form. Choices: - 'constant': Constant diffusion - 'SBDM': Score-based diffusion matching - 'sigma': Proportional to noise schedule - 'linear': Linear decay - 'decreasing': Faster decay towards t=1 - 'increasing-decreasing': Peak at midpoint | `'SBDM'` |
| `norm` | `float` | Scaling factor for diffusion. | `1.0` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | Diffusion coefficient tensor. |

### `compute_drift(x, t)`

Compute drift coefficients for score-based parameterization.

For the probability flow ODE in score parameterization: dx = \[-drift\_mean + drift\_var \* score\] dt

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Current state of shape (batch\_size, ...). | *required* |
| `t` | `Tensor` | Time values of shape (batch\_size,). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tuple[Tensor, Tensor]` | Tuple of (drift\_mean, drift\_var) for score parameterization. |

### `compute_sigma_t(t)`

Compute the noise coefficient \\(\\sigma(t)\\) and its time derivative.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `t` | `Tensor` | Time tensor of shape (batch\_size, ...). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tuple[Tensor, Tensor]` | Tuple of (\\(\\sigma(t)\\), \\(\\dot{\\sigma}(t)\\)). |

### `interpolate(x0, x1, t)`

Compute the interpolated sample \\(x\_t\\) and conditional velocity \\(u\_t\\).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x0` | `Tensor` | Noise samples of shape (batch\_size, ...). | *required* |
| `x1` | `Tensor` | Data samples of shape (batch\_size, ...). | *required* |
| `t` | `Tensor` | Time values of shape (batch\_size,). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tuple[Tensor, Tensor]` | Tuple of (x\_t, u\_t) where: - x\_t = α(t) x₁ + σ(t) x₀ - u\_t = α̇(t) x₁ + σ̇(t) x₀ |

### `score_to_velocity(score, x, t)`

Convert score prediction to velocity.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `score` | `Tensor` | Predicted score of shape (batch\_size, ...). | *required* |
| `x` | `Tensor` | Current state of shape (batch\_size, ...). | *required* |
| `t` | `Tensor` | Time values of shape (batch\_size,). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | Velocity tensor of shape (batch\_size, ...). |

### `velocity_to_noise(velocity, x, t)`

Convert velocity prediction to noise prediction.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `velocity` | `Tensor` | Predicted velocity of shape (batch\_size, ...). | *required* |
| `x` | `Tensor` | Current state of shape (batch\_size, ...). | *required* |
| `t` | `Tensor` | Time values of shape (batch\_size,). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | Noise tensor of shape (batch\_size, ...). |

### `velocity_to_score(velocity, x, t)`

Convert velocity prediction to score.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `velocity` | `Tensor` | Predicted velocity of shape (batch\_size, ...). | *required* |
| `x` | `Tensor` | Current state of shape (batch\_size, ...). | *required* |
| `t` | `Tensor` | Time values of shape (batch\_size,). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | Score tensor of shape (batch\_size, ...). |

## `BaseLoss`

Bases: `Schedulable`, `TorchEBMModule`, `ABC`

Abstract base class for loss functions used in energy-based models.

Distributed reduction semantics: losses reduce with means over the local batch. Combined with the gradient averaging of data-parallel wrappers (DDP, FSDP), parameter gradients equal the global-batch mean exactly when per-rank batch sizes are equal; with unequal batches the smaller ranks are over-weighted. Batch-global statistics (couplings, trimmed means) stay rank-local unless a component takes an explicit `process_group`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `dtype` | `dtype` | Data type for computations. | `float32` |
| `device` | `Optional[Union[str, device]]` | Device for computations. | `None` |

### `__init__(dtype=torch.float32, device=None, cfg_dropout=0.0, null_condition=None, check_conditioning=True, reduction='mean', *args, **kwargs)`

Initialize the base loss class.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `dtype` | `dtype` | Data type for computations. | `float32` |
| `device` | `Optional[Union[str, device]]` | Device for computations. | `None` |
| `cfg_dropout` | `float` | Classifier-free-guidance label dropout: probability of replacing the `y` conditioning with `null_condition` per sample during training. 0 (default) disables dropout; applies only in training mode and only when `y` is passed. | `0.0` |
| `null_condition` | `Union[int, float, Tensor, Callable, None]` | Null condition for dropped samples: an int (the `num_classes` label convention), a tensor broadcast over the non-batch dims (e.g. a zero embedding), or a callable `(y, mask) -> y`. Required when `cfg_dropout > 0`. | `None` |
| `check_conditioning` | `bool` | If True (default), verify on the first conditional loss call that the model actually consumes `y` (same input, two distinct in-batch y values; identical outputs raise instead of silently training an unconditional model). Set False for models this probe misjudges, e.g. stochastic-in-eval backbones. | `True` |
| `reduction` | `str` | `"mean"`, `"sum"`, or `"none"`, as in `torch.nn.functional`; used by the loss signatures. | `'mean'` |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If constructor arguments remain that no class in the loss's MRO binds; the message lists the supported parameters and the installed torchebm version. |
| `ValueError` | If `cfg_dropout` is outside \[0, 1\], or positive without a `null_condition`, or if `reduction` is unknown. |

### `__repr__()`

Return a string representation of the loss function.

### `__str__()`

Return a string representation of the loss function.

### `forward(x, *args, **kwargs)`

Computes the loss value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Input data tensor from the target distribution. | *required* |
| `*args` |  | Additional positional arguments. | `()` |
| `**kwargs` |  | Additional keyword arguments. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: The computed scalar loss value. |

## `BaseModel`

Bases: `TorchEBMModule`, `ABC`

Abstract base class for energy-based models (EBMs).

This class provides a unified interface for defining EBMs, which represent the unnormalized negative log-likelihood of a probability distribution. It supports both analytical models and trainable neural networks.

Subclasses implement `forward(x)` returning the energy; `AnalyticModel` is the base for models with a closed-form score.

Calling the model returns the output selected by `prediction_type`:

- `"energy"` (default): the energy \\(E(x)\\), shape (batch\_size,).
- `"score"`: the score \\(-\\nabla\_x E(x)\\), shape of `x`.
- `("energy", "score")`: both, from a single forward pass.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `dtype` | `dtype` | Data type for computations. | `float32` |
| `device` |  | Device for computations. | `None` |
| `prediction_type` | `Union[str, Tuple[str, str]]` | Output of the model call; keyword-only. | `'energy'` |
| `functional_model` | `Optional[Module]` | Hook-free instance of the same architecture, used by `torch.func.functional_call` to train through the score when the parameters are FSDP2 (DTensor) shards; its own parameters are never used, so build it on the meta device. Held as structure only, not registered as a submodule. Keyword-only. | `None` |

### `__call__(x, *args, **kwargs)`

Return the output selected by `prediction_type`.

The score is computed by autograd through `forward`. Under grad mode it keeps its graph (`create_graph=True`), so a loss on the score trains the model; under `torch.no_grad()` it is detached. `force_fp32_gradient` applies as in `gradient`.

> [!NOTE]
>
> Training through the score is a second-order backward. Under DDP it is exact with the default `static_graph=False` when every parameter receives a gradient: build the energy head without an output bias, which the score does not depend on. Under FSDP2 it runs through `functional_model` (see `_sharded_energy_and_score`).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Input tensor of shape (batch\_size, \*input\_dims). | *required* |
| `*args` | `Any` | Positional arguments forwarded to `forward`. | `()` |
| `**kwargs` | `Any` | Keyword arguments forwarded to `forward` (e.g. `y=`). | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Union[Tensor, Tuple[Tensor, Tensor]]` | The energy, the score, or the tuple `(energy, score)`. |

Raises:

| Type | Description |
| --- | --- |
| `RuntimeError` | If a score is requested under `torch.inference_mode()`, where autograd is unavailable, or under grad mode with FSDP2 (DTensor) parameters and no `functional_model`. |

### `__init__(dtype=torch.float32, device=None, *args, prediction_type='energy', functional_model=None, **kwargs)`

Initializes the BaseModel base class.

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If constructor arguments remain that no class in the model's MRO binds; the message lists the supported parameters and the installed torchebm version. |
| `ValueError` | If `prediction_type` is not `"energy"`, `"score"`, or `("energy", "score")`, or if `functional_model` is not an energy model. |

### `forward(x)`

Computes the scalar energy value for each input sample.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Input tensor of shape (batch\_size, \*input\_dims). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: Tensor of scalar energy values with shape (batch\_size,). |

### `gradient(x, model_kwargs=None)`

Computes the gradient of the energy function with respect to the input, \\(\\nabla\_x E(x)\\).

Deprecated: build the model with `prediction_type="score"` and call it for the score \\(-\\nabla\_x E(x)\\), or with `("energy", "score")` for both; a closed-form gradient belongs in `AnalyticModel._score`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Input tensor of shape (batch\_size, \*input\_dims). | *required* |
| `model_kwargs` | `Optional[dict]` | Conditioning arguments forwarded to `forward(x, **model_kwargs)` (e.g. class labels). `None` (the default) reproduces the unconditional call exactly, so analytic `gradient(self, x)` overrides remain valid. Tensor values should already be device-resident (samplers normalize them once at `sample()` entry); they are **not** dtype-cast here, unlike `x`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: Gradient tensor of the same shape as `x`. |

## `BaseModelCoupling`

Bases: `BaseCoupling`

Family base for couplings that generate the target from a model map.

The template `couple` runs under `torch.no_grad()` and returns \\((x\_0, \\Phi(x\_0))\\); any incoming `x1` is ignored (documented family behavior; the argument stays optional for standalone use: `coupling(x0)`). Concretes supply `_generate`, the map evaluation. This is the reflow / rectified-flow shape; iterative-Markovian-fitting couplings (DSBM) reuse the same machinery.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `model` | `Any` | The map object (sampler, module, callable) `_generate` uses. | *required* |

## `BaseRungeKuttaIntegrator`

Bases: `BaseIntegrator`

Abstract base class for explicit Runge-Kutta ODE integrators.

Subclasses define a Butcher tableau via the abstract properties `tableau_a`, `tableau_b`, and `tableau_c` and automatically inherit generic stepping and integration logic.

For an \\(s\\)-stage explicit RK method the update reads

\\\[ k\_i = f\\!\\bigl(x + h \\sum\_{j=0}^{i-1} a\_{ij}\\,k\_j,\\; t + c\_i\\,h\\bigr), \\quad i = 0,\\ldots,s{-}1 \\\]

\\\[ x\_{n+1} = x\_n + h \\sum\_{i=0}^{s-1} b\_i\\,k\_i \\\]

**Adaptive step-size control** is available automatically for subclasses that define `error_weights` and `order`. When `adaptive=True` is passed to `integrate` (or left as `None` for auto-detection), the integrator uses an embedded error pair to control the step size.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `device` | `Optional[device]` | Device for computations. | `None` |
| `dtype` | `Optional[dtype]` | Data type for computations. | `None` |
| `atol` | `float` | Absolute tolerance for adaptive stepping. | `1e-06` |
| `rtol` | `float` | Relative tolerance for adaptive stepping. | `0.001` |
| `max_steps` | `int` | Maximum number of steps (accepted + rejected) before raising `RuntimeError`. | `10000` |
| `safety` | `float` | Safety factor for step-size adjustment (\< 1). | `0.9` |
| `min_factor` | `float` | Minimum step-size shrink factor. | `0.2` |
| `max_factor` | `float` | Maximum step-size growth factor. | `10.0` |
| `max_step_size` | `float` | Maximum absolute step size allowed during adaptive integration. Defaults to `inf` (no limit). | `float('inf')` |
| `norm` | `Optional[Callable[[Tensor], Tensor]]` | Callable `norm(tensor) -> scalar` used to measure the local error. Defaults to the RMS norm \\(\\sqrt{\\mathrm{mean}(x^2)}\\). | `None` |

> [!NOTE]
>
> **Example**
>
> Python
>
> ```python
> from torchebm.core import BaseRungeKuttaIntegrator
> import torch
>
> class MidpointIntegrator(BaseRungeKuttaIntegrator):
>     @property
>     def tableau_a(self):
>         return ((), (0.5,))
>
>     @property
>     def tableau_b(self):
>         return (0.0, 1.0)
>
>     @property
>     def tableau_c(self):
>         return (0.0, 0.5)
>
> integrator = MidpointIntegrator()
> state = {"x": torch.randn(100, 2)}
> drift = lambda x, t: -x
> result = integrator.step(state, step_size=0.01, drift=drift)
> ```

### `error_weights`

Error estimation weights \\(e\_i = b\_i - \\hat{b}\_i\\).

Return `None` (the default) for methods without an embedded pair. For FSAL methods the tuple has `n_stages + 1` entries; for non-FSAL methods it has `n_stages` entries.

### `fsal`

Whether the method has the First Same As Last property.

When `True` the integrator evaluates one extra stage at the accepted solution and reuses it as the first stage of the next step, saving one drift evaluation per accepted step.

### `n_stages`

Number of stages *s* in the method.

### `order`

Order *p* of the higher-order solution.

Used in the step-size control exponent \\(-1/p\\). Return `None` (the default) for methods without adaptive support.

### `tableau_a`

Lower-triangular RK matrix \\(a\_{ij}\\).

`tableau_a[i]` contains coefficients \\(a\_{i0}, \\ldots, a\_{i,i-1}\\) for explicit methods; for diagonally-implicit (DIRK) methods the row extends to \\(a\_{ii}\\) (length `i+1`). A stage with non-zero diagonal entry `a[i, i]` is solved by Picard iteration in `_evaluate_stages`. The first row is the empty tuple `()` for explicit methods.

### `tableau_b`

Weights \\(b\_i\\) used to combine stages into the final update.

### `tableau_c`

Nodes \\(c\_i\\): time-fraction offsets for each stage evaluation.

### `integrate(state, step_size, n_steps, *, drift=None, t=None, adaptive=None, inference_mode=False)`

Integrate the state over a time interval (ODE).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `state` | `Dict[str, Tensor]` | Mapping with key `"x"` holding the position tensor. | *required* |
| `step_size` | `Tensor` | Uniform step size (fixed mode) or initial step size (adaptive mode). | *required* |
| `n_steps` | `int` | Number of integration steps (fixed mode) or, together with `step_size`, defines the integration interval when `t` is `None`. | *required* |
| `drift` | `Optional[Callable[[Tensor, Tensor], Tensor]]` | Explicit drift callable `f(x, t)`. | `None` |
| `t` | `Optional[Tensor]` | 1-D time grid. Built from `step_size` when `None`. In adaptive mode only `t[0]` and `t[-1]` are used. | `None` |
| `adaptive` | `Optional[bool]` | `True` for adaptive step-size control, `False` for fixed-step. When `None` (default) adaptive mode is used automatically if `error_weights` is defined. | `None` |
| `inference_mode` | `bool` | When `True`, wraps computation in `torch.inference_mode()` for faster execution without gradient tracking. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `Dict[str, Tensor]` | Updated state dict `{"x": x_final}`. |

### `step(state, step_size, *, drift=None, t=None)`

Advance the state by one deterministic RK step.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `state` | `Dict[str, Tensor]` | Mapping containing `"x"` position tensor. | *required* |
| `step_size` | `Tensor` | Step size for the integration. | *required* |
| `drift` | `Optional[Callable[[Tensor, Tensor], Tensor]]` | Explicit drift callable `f(x, t)`. | `None` |
| `t` | `Optional[Tensor]` | Current time tensor (batch,). | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Dict[str, Tensor]` | Updated state dict `{"x": x_new}`. |

## `BaseSDERungeKuttaIntegrator`

Bases: `BaseRungeKuttaIntegrator`

Runge-Kutta integrator with additive SDE noise.

Extends `BaseRungeKuttaIntegrator` to solve Ito SDEs of the form

\\\[ \\mathrm{d}x = f(x,t)\\,\\mathrm{d}t + \\sqrt{2D(x,t)}\\,\\mathrm{d}W\_t \\\]

The stochastic term is applied as an Euler-order additive correction after the deterministic RK update:

\\\[ x\_{n+1} = \\underbrace{x\_n + h \\sum\_{i} b\_i\\,k\_i}\_{\\text{RK update}} + \\sqrt{2\\,D(x\_n, t\_n)}\\,\\Delta W\_n \\\]

Because the noise is added independently of the RK stages, the strong convergence order is \\(0.5\\) (Euler--Maruyama level) regardless of the underlying RK scheme order. The higher-order RK tableau improves only the deterministic component.

When `diffusion` is omitted the integrator reduces to its parent ODE behaviour.

### `integrate(state, step_size, n_steps, *, drift=None, diffusion=None, noise_scale=None, t=None, adaptive=None, inference_mode=False, generator=None)`

Integrate the state over a time interval (ODE or SDE).

When `diffusion` or `noise_scale` is provided the integration uses fixed-step SDE mode. Adaptive step-size control is available only for the ODE case (no diffusion).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `state` | `Dict[str, Tensor]` | Mapping with key `"x"`. | *required* |
| `step_size` | `Tensor` | Step size (fixed) or initial step size (adaptive). | *required* |
| `n_steps` | `int` | Number of integration steps. | *required* |
| `drift` | `Optional[Callable[[Tensor, Tensor], Tensor]]` | Explicit drift callable `f(x, t)`. | `None` |
| `diffusion` | `Optional[Callable[[Tensor, Tensor], Tensor]]` | Time-dependent diffusion callable `D(x, t)`. | `None` |
| `noise_scale` | `Optional[Tensor]` | Scalar whose square is used as \\(D\\) when `diffusion` is not given. | `None` |
| `t` | `Optional[Tensor]` | 1-D time grid. | `None` |
| `adaptive` | `Optional[bool]` | `True` for adaptive (ODE only), `False` for fixed. | `None` |
| `inference_mode` | `bool` | When `True`, wraps computation in `torch.inference_mode()` for faster execution without gradient tracking. | `False` |
| `generator` | `Optional[Generator]` | RNG for the Wiener noise on the SDE path; the global RNG when `None`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Dict[str, Tensor]` | Updated state dict `{"x": x_final}`. |

### `step(state, step_size, *, drift=None, diffusion=None, noise=None, noise_scale=None, t=None, generator=None)`

Advance the state by one RK step with optional SDE noise.

The deterministic update uses the Butcher tableau defined by the subclass. When a diffusion coefficient is provided, additive Wiener noise is appended at Euler--Maruyama order (strong order \\(0.5\\)).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `state` | `Dict[str, Tensor]` | Mapping containing `"x"` position tensor. | *required* |
| `step_size` | `Tensor` | Step size for the integration. | *required* |
| `drift` | `Optional[Callable[[Tensor, Tensor], Tensor]]` | Explicit drift callable `f(x, t)`. | `None` |
| `diffusion` | `Optional[Tensor]` | Diffusion coefficient \\(D(x, t)\\) tensor. | `None` |
| `noise` | `Optional[Tensor]` | Pre-sampled noise tensor. When `None`, standard normal noise is generated internally. | `None` |
| `noise_scale` | `Optional[Tensor]` | Scalar whose square is used as \\(D\\) when `diffusion` is not given. | `None` |
| `t` | `Optional[Tensor]` | Current time tensor (batch,). | `None` |
| `generator` | `Optional[Generator]` | RNG for the internally generated Wiener noise; the global RNG when `None`. Ignored when `noise` is supplied. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Dict[str, Tensor]` | Updated state dict `{"x": x_new}`. |

## `BaseSampler`

Bases: `Schedulable`, `TorchEBMModule`, `ABC`

Abstract base class for samplers.

The model is an argument of the call, as the function is for `torchdiffeq.odeint`:

Python

```python
sampler = LangevinDynamics(step_size=0.1, noise_scale=1.0)
x = sampler(model, x0, n_steps=100)
```

`forward` runs the sampler's updates with the model called as `model(x)` (`timestep_conditioned=False`) or `model(x, t)`, matching `model.prediction_type` to what the sampler consumes (`prediction_type`): equal types pass through, a tuple such as `("energy", "score")` is indexed, and an energy is differentiated into the score. A model without the attribute, or declaring `None`, is taken to output what the sampler consumes. Step sizes, noise scales and temperatures are `BaseScheduler` parameters set at construction, reset at every call and advanced once per step together with those of a `Schedulable` model such as `RepulsiveInteraction`; `FlowSampler` also accepts a custom time grid per call.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `model` | `Module` | Deprecated. Model sampled by `sample()`; pass the model to the call instead. | `None` |
| `dtype` | `dtype` | The data type for computations. | `float32` |
| `device` | `Optional[Union[str, device]]` | The device for computations. | `None` |

**Sampling output contract**

`sample(return_diagnostics=False)` → `Tensor`. `sample(return_diagnostics=True)` → `(Tensor, Dict[str, Tensor])` where the dict's keys are sampler-specific metric names and values have shape `[n_kept, ...]`. Standard keys (when produced):

- `"mean"` (`[n_kept, *data_shape]`): batch-mean of `x` at each kept step.
- `"var"` (`[n_kept, *data_shape]`): batch-variance of `x`.
- `"energy"` (`[n_kept]`): batch-mean energy at each kept step.
- `"acceptance_rate"` (`[n_kept]`): MH-acceptance fraction (HMC).

When `thin > 1`, `n_kept = n_steps // thin`. Otherwise `n_kept = n_steps`.

Each sampler's `sample()` docstring lists the keys it produces.

### `forward(model, x, *, n_steps=50, generator=None, model_kwargs=None, return_trajectory=False)`

Run `n_steps` updates of `model` from `x`.

Runs on the device and dtype of `x`, under `torch.no_grad()`, with the schedulers reset at the start.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `model` | `Module` | Model called at every evaluation; see the class docstring for how its output is matched to the sampler. | *required* |
| `x` | `Tensor` | Initial state of shape `(batch_size, *sample_shape)`. | *required* |
| `n_steps` | `int` | Number of sampler updates. | `50` |
| `generator` | `Optional[Generator]` | RNG for the sampler's noise; the global RNG when `None`. | `None` |
| `model_kwargs` | `Optional[Dict[str, Any]]` | Conditioning arguments forwarded to the model at every evaluation. | `None` |
| `return_trajectory` | `bool` | If True, return the state after every update, shape `(batch_size, n_steps, *sample_shape)`, instead of the final state. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | The final state, or the trajectory. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `model.prediction_type` cannot feed the sampler. |

### `reset_schedulers(model=None)`

Reset the schedulers of this sampler and of a `Schedulable` model.

### `sample(x=None, dim=None, n_steps=100, n_samples=1, thin=1, return_trajectory=False, return_diagnostics=False, reset_schedulers=True, *, generator=None)`

Run the sampling process.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Optional[Tensor]` | Initial state. If `None`, samples from `N(0, I)`. | `None` |
| `dim` | `Optional[Union[int, Tuple[int, ...]]]` | Dimension (int) or shape (tuple) of the state space, used when `x is None`. Samplers that can infer it from the model (the HMC family, via `model.mean`) accept `None`; otherwise a `ValueError` is raised. | `None` |
| `n_steps` | `int` | Number of MCMC steps. | `100` |
| `n_samples` | `int` | Number of parallel chains/samples. | `1` |
| `thin` | `int` | Keep every `thin`-th sample. Final stored length is `n_steps // thin`. Must be `>= 1`. | `1` |
| `return_trajectory` | `bool` | If True, return the full kept trajectory of shape `[n_samples, n_steps // thin, *data_shape]` instead of the final state. | `False` |
| `return_diagnostics` | `bool` | If True, also return a `Dict[str, torch.Tensor]` of per-step metrics. See class docstring for the key contract. | `False` |
| `reset_schedulers` | `bool` | If True (default), reset registered schedulers before sampling so each call starts from step 0. Pass False for lifetime schedules driven by an outer training loop. | `True` |
| `generator` | `Optional[Generator]` | RNG for every draw this call makes (initial state, MCMC noise, accept/reject). `None` (default) uses the global RNG, reproducing the pre-existing behavior exactly. A generator is bound to the device it was created for, so it must match the sampler's device. In distributed runs, seed one generator per rank (e.g. `base_seed + rank`) to decorrelate chains. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Union[Tensor, Tuple[Tensor, Dict[str, Tensor]]]` | Either a tensor of samples (or trajectory) of shape |
| `Union[Tensor, Tuple[Tensor, Dict[str, Tensor]]]` | `[n_samples, *data_shape]` or `[n_samples, n_steps // thin, *data_shape]`, |
| `Union[Tensor, Tuple[Tensor, Dict[str, Tensor]]]` | optionally paired with a diagnostics dict if `return_diagnostics=True`. |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `thin < 1`, or if `x` is `None` and `dim` is `None` for samplers that cannot infer the state shape. |

### `step_schedulers(model=None)`

Advance the schedulers of this sampler and of a `Schedulable` model.

## `BaseScheduler`

Bases: `ABC`

Abstract base class for parameter schedulers.

This class provides the foundation for all parameter scheduling strategies in TorchEBM. Schedulers are used to dynamically adjust parameters such as step sizes, noise scales, learning rates, and other hyperparameters during training or sampling processes.

The scheduler maintains an internal step counter and computes parameter values based on the current step. Subclasses must implement the `_compute_value` method to define the specific scheduling strategy.

> [!NOTE]
>
> **Mathematical Foundation**
>
> A scheduler defines a function \\(f: \\mathbb{N} \\to \\mathbb{R}\\) that maps step numbers to parameter values:
>
> \\\[v(t) = f(t)\\\]
>
> where \\(t\\) is the current step count and \\(v(t)\\) is the parameter value at step \\(t\\).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Initial parameter value at step 0. | *required* |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `start_value` | `float` | The initial parameter value. |
| `current_value` | `float` | The current parameter value. |
| `step_count` | `int` | Number of steps taken since initialization or last reset. |

> [!NOTE]
>
> **Creating a Custom Scheduler**
>
> Python
>
> ```python
> class CustomScheduler(BaseScheduler):
>     def __init__(self, start_value: float, factor: float):
>         super().__init__(start_value)
>         self.factor = factor
>
>     def _compute_value(self) -> float:
>         return self.start_value * (self.factor ** self.step_count)
>
> scheduler = CustomScheduler(start_value=1.0, factor=0.9)
> for i in range(5):
>     value = scheduler.step()
>     print(f"Step {i+1}: {value:.4f}")
> ```

> [!TIP]
>
> **State Management**
>
> Python
>
> ```python
> scheduler = ExponentialDecayScheduler(start_value=0.1, decay_rate=0.95)
> # Take some steps
> for _ in range(10):
>     scheduler.step()
>
> # Save state
> state = scheduler.state_dict()
>
> # Reset and restore
> scheduler.reset()
> scheduler.load_state_dict(state)
> ```

### `__init__(start_value)`

Initialize the base scheduler.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Initial parameter value. Must be a finite number. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `TypeError` | If start\_value is not a float or int. |

### `get_value()`

Get the current parameter value without advancing the scheduler.

This method returns the current parameter value without modifying the scheduler's internal state. Use this when you need to query the current value without stepping.

Returns:

| Name | Type | Description |
| --- | --- | --- |
| `float` | `float` | The current parameter value. |

> [!NOTE]
>
> **Query Current Value**
>
> Python
>
> ```python
> scheduler = ConstantScheduler(start_value=0.5)
> print(scheduler.get_value())  # 0.5
> scheduler.step()
> print(scheduler.get_value())  # 0.5 (still constant)
> ```

### `load_state_dict(state_dict)`

Load the scheduler's state from a dictionary.

This method restores the scheduler's internal state from a dictionary previously created by `state_dict()`. This is useful for resuming training or sampling from a checkpoint.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `state_dict` | `Dict[str, Any]` | Dictionary containing the scheduler state. Should be an object returned from a call to `state_dict()`. | *required* |

> [!NOTE]
>
> **State Restoration**
>
> Python
>
> ```python
> scheduler1 = LinearScheduler(start_value=1.0, end_value=0.0, n_steps=100)
> for _ in range(25):
>     scheduler1.step()
> state = scheduler1.state_dict()
>
> scheduler2 = LinearScheduler(start_value=1.0, end_value=0.0, n_steps=100)
> scheduler2.load_state_dict(state)
> print(scheduler2.step_count)  # 25
> ```

### `reset()`

Reset the scheduler to its initial state.

This method resets both the step counter and current value to their initial states, effectively restarting the scheduling process.

> [!NOTE]
>
> **Reset Example**
>
> Python
>
> ```python
> scheduler = LinearScheduler(start_value=1.0, end_value=0.0, n_steps=10)
> for _ in range(5):
>     scheduler.step()
> print(f"Before reset: step={scheduler.step_count}, value={scheduler.current_value}")
> scheduler.reset()
> print(f"After reset: step={scheduler.step_count}, value={scheduler.current_value}")
> ```

### `state_dict()`

Return the state of the scheduler as a dictionary.

This method returns a dictionary containing all the scheduler's internal state, which can be used to save and restore the scheduler's state.

Returns:

| Type | Description |
| --- | --- |
| `Dict[str, Any]` | Dict\[str, Any\]: Dictionary containing the scheduler's state. |

> [!NOTE]
>
> **State Management**
>
> Python
>
> ```python
> scheduler = CosineScheduler(start_value=1.0, end_value=0.0, n_steps=100)
> for _ in range(50):
>     scheduler.step()
> state = scheduler.state_dict()
> print(state['step_count'])  # 50
> ```

### `step()`

Advance the scheduler by one step and return the new parameter value.

This method increments the internal step counter and computes the new parameter value using the scheduler's strategy. The computed value becomes the new current value.

Returns:

| Name | Type | Description |
| --- | --- | --- |
| `float` | `float` | The new parameter value after stepping. |

> [!NOTE]
>
> **Basic Usage**
>
> Python
>
> ```python
> scheduler = ExponentialDecayScheduler(start_value=1.0, decay_rate=0.9)
> print(f"Initial: {scheduler.get_value()}")  # 1.0
> print(f"Step 1: {scheduler.step()}")        # 0.9
> print(f"Step 2: {scheduler.step()}")        # 0.81
> ```

## `BaseScoreMatching`

Bases: `BaseLoss`

Abstract base class for Score Matching based loss functions.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `model` | `BaseModel` | The energy-based model to be trained. | *required* |
| `noise_scale` | `float` | The scale of noise for perturbation in denoising variants. | `0.01` |
| `regularization_strength` | `float` | The coefficient for regularization terms. | `0.0` |
| `use_autograd` | `bool` | If True, compute the score by differentiating `model` in place. If False, use the functional path: `torch.func.functional_call` on a hook-free module with the model's current parameters. The functional path is required when the model's parameters are sharded DTensors (e.g. FSDP2 `fully_shard`), whose forward/backward hooks cannot run the second-order backward score matching needs. | `True` |
| `hutchinson_samples` | `int` | The number of random samples for Hutchinson's trick. | `1` |
| `custom_regularization` | `Optional[Callable]` | An optional function for custom regularization. | `None` |
| `functional_model` | `Optional[Module]` | Hook-free module used by the functional path in place of `model` for `functional_call`. Required when `model` holds FSDP-managed submodules (their hooks fire even under `functional_call`); pass an unwrapped instance of the same architecture. Ignored by the autograd path. Held as a structural template only: not registered as a submodule, its own parameters are never used. | `None` |

### `functional_model`

Template module for the functional score path (never trained).

### `__repr__()`

Return a string representation of the loss function.

### `__str__()`

Return a string representation of the loss function.

### `add_regularization(loss, x, custom_reg_fn=None, reg_strength=None, model_kwargs=None)`

Adds regularization terms to the loss.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `loss` | `Tensor` | The current loss value. | *required* |
| `x` | `Tensor` | The input tensor. | *required* |
| `custom_reg_fn` | `Optional[Callable]` | An optional custom regularization function. | `None` |
| `reg_strength` | `Optional[float]` | An optional regularization strength. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: The loss with the regularization term added. |

### `compute_loss(x, *args, **kwargs)`

Computes the specific score matching loss variant.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Input data tensor. | *required* |
| `*args` |  | Additional positional arguments. | `()` |
| `**kwargs` |  | Additional keyword arguments. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: The specific score matching loss. |

### `compute_score(x, noise=None, model_kwargs=None)`

Computes the score function, \\(\\nabla\_x E(x)\\).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | The input data tensor. | *required* |
| `noise` | `Optional[Tensor]` | Optional noise tensor for perturbed variants. | `None` |
| `model_kwargs` | `Optional[dict]` | Conditioning arguments forwarded to the model (e.g. class labels). This is the single funnel every score-matching variant routes its model call through, so passing it here conditions all variants. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: The score function evaluated at `x` or `x + noise`. |

### `forward(x, *args, **kwargs)`

Computes the score matching loss given input data.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Input data tensor. | *required* |
| `*args` |  | Additional positional arguments. | `()` |
| `**kwargs` |  | Additional keyword arguments. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | torch.Tensor: The computed score matching loss. |

### `perturb_data(x, generator=None)`

Perturbs the input data with Gaussian noise for denoising variants.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x` | `Tensor` | Input data tensor. | *required* |
| `generator` | `Optional[Generator]` | RNG for the Gaussian noise; the global RNG when `None`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Tuple[Tensor, Tensor]` | Tuple\[torch.Tensor, torch.Tensor\]: A tuple containing the perturbed data and the noise that was added. |

## `BaseSymplecticIntegrator`

Bases: `BaseIntegrator`

Base class for symplectic integrators of Hamiltonian dynamics.

Symplectic integrators advance a phase-space state dict with keys `"x"` (position) and `"p"` (momentum) while preserving the symplectic form, which makes them time-reversible and suitable for Metropolis-Hastings proposals (HMC family). Two callback contracts exist, distinguished by the `separable` class attribute:

- `separable = True`: separable Hamiltonians \\( H(x, p) = U(x) + K(p) \\). Subclasses take a `drift(x, t)` callable (\\( = -\\nabla\_x U \\)) and an optional `mass` term (`LeapfrogIntegrator`).
- `separable = False`: general non-separable Hamiltonians. Subclasses take `force(x, p, t)` and `velocity(x, p, t)` callables (`GeneralisedLeapfrogIntegrator`).

Subclass `integrate` implementations must honor `inference_mode=True` by re-entering themselves under `torch.inference_mode()`.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `separable` | `bool` | Whether the integrator assumes a separable Hamiltonian. |
| `_SAFE_CLAMP` | `float` | Magnitude bound applied to forces/state in safe mode. |

## `BoothModel`

Bases: `AnalyticModel`

Energy-based model for the two-dimensional Booth function.

## `ConstantScheduler`

Bases: `BaseScheduler`

Scheduler that maintains a constant parameter value.

This scheduler returns the same value at every step, effectively providing no scheduling. It's useful as a baseline or when you want to disable scheduling for certain parameters while keeping the scheduler interface.

> [!NOTE]
>
> **Mathematical Formula**
>
> \\\[v(t) = v\_0 \\text{ for all } t \\geq 0\\\]
>
> where \\(v\_0\\) is the start\_value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | The constant value to maintain. | *required* |

> [!NOTE]
>
> **Basic Usage**
>
> Python
>
> ```python
> scheduler = ConstantScheduler(start_value=0.01)
> for i in range(5):
>     value = scheduler.step()
>     print(f"Step {i+1}: {value}")  # Always prints 0.01
> ```

> [!TIP]
>
> **Using with Samplers**
>
> Python
>
> ```python
> from torchebm.samplers import LangevinDynamics
> constant_step = ConstantScheduler(start_value=0.05)
> sampler = LangevinDynamics(
>     energy_function=energy_fn,
>     step_size=constant_step,
>     noise_scale=0.1
> )
> ```

## `CosineScheduler`

Bases: `BaseScheduler`

Scheduler with cosine annealing.

This scheduler implements cosine annealing, which provides a smooth transition from the start value to the end value following a cosine curve. Cosine annealing is popular in deep learning as it provides fast initial decay followed by slower decay, which can help with convergence.

> [!NOTE]
>
> **Mathematical Formula**
>
> \\\[v(t) = \\begin{cases} v\_{end} + (v\_0 - v\_{end}) \\times \\frac{1 + \\cos(\\pi t/T)}{2}, & \\text{if } t \< T \\\\ v\_{end}, & \\text{if } t \\geq T \\end{cases}\\\]
>
> where:
>
> - \\(v\_0\\) is the start\_value
> - \\(v\_{end}\\) is the end\_value
> - \\(T\\) is n\_steps
> - \\(t\\) is the current step count

> [!NOTE]
>
> **Cosine Curve Properties**
>
> The cosine function creates a smooth S-shaped curve that starts with rapid decay and gradually slows down as it approaches the end value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Starting parameter value. | *required* |
| `end_value` | `float` | Target parameter value. | *required* |
| `n_steps` | `int` | Number of steps to reach the final value. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If n\_steps is not positive. |

> [!NOTE]
>
> **Step Size Annealing**
>
> Python
>
> ```python
> scheduler = CosineScheduler(start_value=0.1, end_value=0.001, n_steps=100)
> values = []
> for i in range(10):
>     value = scheduler.step()
>     values.append(value)
>     if i < 3:  # Show first few values
>         print(f"Step {i+1}: {value:.6f}")
> # Shows smooth decay: 0.099951, 0.099606, 0.098866, ...
> ```

> [!TIP]
>
> **Learning Rate Scheduling**
>
> Python
>
> ```python
> lr_scheduler = CosineScheduler(
>     start_value=0.01, end_value=0.0001, n_steps=1000
> )
> # In training loop
> for epoch in range(1000):
>     lr = lr_scheduler.step()
>     # Update optimizer learning rate
> ```

> [!NOTE]
>
> **Noise Scale Annealing**
>
> Python
>
> ```python
> noise_scheduler = CosineScheduler(
>     start_value=1.0, end_value=0.01, n_steps=500
> )
> sampler = LangevinDynamics(
>     energy_function=energy_fn,
>     step_size=0.01,
>     noise_scale=noise_scheduler
> )
> ```

### `__init__(start_value, end_value, n_steps)`

Initialize the cosine scheduler.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Starting parameter value. | *required* |
| `end_value` | `float` | Target parameter value. | *required* |
| `n_steps` | `int` | Number of steps to reach the final value. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If n\_steps is not positive. |

## `CouplingResult`

Result of a coupling.

Iterates as the pair, so the idiomatic unpacking always works:

Python

```python
x0, x1 = coupling(x0, x1)
```

Extra information rides as attributes and is never part of the iteration, so appending optional fields can never break unpacking. Consumers that need extras access them by name:

Python

```python
res = coupling(x0, x1)
x0, x1 = res
if res.weights is not None:
    ...  # per-pair importance weights (unbalanced / reweighted OT)
```

> [!NOTE]
>
> `tuple(result)` and `list(result)` yield the pair only; extras are attribute-access. Future extras (e.g. transport plans, alignment transforms) are appended as `Optional[...] = None` fields.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `x0` | `Tensor` | Source samples of shape (batch\_size, ...). |
| `x1` | `Tensor` | Target samples of shape (batch\_size, ...). |
| `weights` | `Optional[Tensor]` | Optional per-pair weights of shape (batch\_size,). `None` means uniform. Produced by unbalanced/reweighted couplings; weight-aware consumers use them as importance weights. |

## `DoubleWellModel`

Bases: `AnalyticModel`

Energy-based model for a double-well potential.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `barrier_height` | `float` | The height of the energy barrier between the wells. | `2.0` |
| `b` | `float` | The position of the wells (default is 1.0, creating wells at ±1). | `1.0` |

## `ExponentialDecayScheduler`

Bases: `BaseScheduler`

Scheduler with exponential decay.

This scheduler implements exponential decay of the parameter value according to: \\(v(t) = \\max(v\_{min}, v\_0 \\times \\gamma^t)\\)

Exponential decay is commonly used for step sizes in optimization and sampling algorithms, as it provides rapid initial decay that slows down over time, allowing for both exploration and convergence.

> [!NOTE]
>
> **Mathematical Formula**
>
> \\\[v(t) = \\max(v\_{min}, v\_0 \\times \\gamma^t)\\\]
>
> where:
>
> - \\(v\_0\\) is the start\_value
> - \\(\\gamma\\) is the decay\_rate \\((0 \< \\gamma \\leq 1)\\)
> - \\(t\\) is the step count
> - \\(v\_{min}\\) is the min\_value (lower bound)

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Initial parameter value. | *required* |
| `decay_rate` | `float` | Decay factor applied at each step. Must be in (0, 1\]. | *required* |
| `min_value` | `float` | Minimum value to clamp the result. Defaults to 0.0. | `0.0` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If decay\_rate is not in (0, 1\] or min\_value is negative. |

> [!NOTE]
>
> **Basic Exponential Decay**
>
> Python
>
> ```python
> scheduler = ExponentialDecayScheduler(
>     start_value=1.0, decay_rate=0.9, min_value=0.01
> )
> for i in range(5):
>     value = scheduler.step()
>     print(f"Step {i+1}: {value:.4f}")
> # Output: 0.9000, 0.8100, 0.7290, 0.6561, 0.5905
> ```

> [!TIP]
>
> **Training Loop Integration**
>
> Python
>
> ```python
> step_scheduler = ExponentialDecayScheduler(
>     start_value=0.1, decay_rate=0.995, min_value=0.001
> )
> # In training loop
> for epoch in range(1000):
>     current_step_size = step_scheduler.step()
>     # Use current_step_size in your algorithm
> ```

> [!NOTE]
>
> **Decay Rate Selection**
>
> - **Aggressive decay**: Use smaller decay\_rate (e.g., 0.5)
> - **Gentle decay**: Use larger decay\_rate (e.g., 0.99)
>
> Python
>
> ```python
> # Aggressive decay
> aggressive = ExponentialDecayScheduler(start_value=1.0, decay_rate=0.5)
> # Gentle decay
> gentle = ExponentialDecayScheduler(start_value=1.0, decay_rate=0.99)
> ```

### `__init__(start_value, decay_rate, min_value=0.0)`

Initialize the exponential decay scheduler.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Initial parameter value. | *required* |
| `decay_rate` | `float` | Decay factor applied at each step. Must be in (0, 1\]. | *required* |
| `min_value` | `float` | Minimum value to clamp the result. Defaults to 0.0. | `0.0` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If decay\_rate is not in (0, 1\] or min\_value is negative. |

## `GaussianModel`

Bases: `AnalyticModel`

Energy-based model for a Gaussian distribution.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `mean` | `Tensor` | The mean vector (μ) of the Gaussian distribution. | *required* |
| `cov` | `Tensor` | The covariance matrix (Σ) of the Gaussian distribution. | *required* |

## `HarmonicModel`

Bases: `AnalyticModel`

Energy-based model for a harmonic oscillator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `k` | `float` | The spring constant. | `1.0` |

## `HimmelblauModel`

Bases: `AnalyticModel`

Energy-based model for the two-dimensional Himmelblau function.

## `LinearScheduler`

Bases: `BaseScheduler`

Scheduler with linear interpolation between start and end values.

This scheduler linearly interpolates between a start value and an end value over a specified number of steps. After reaching the end value, it remains constant. Linear scheduling is useful when you want predictable, uniform changes in parameter values.

> [!NOTE]
>
> **Mathematical Formula**
>
> \\\[v(t) = \\begin{cases} v\_0 + (v\_{end} - v\_0) \\times \\frac{t}{T}, & \\text{if } t \< T \\\\ v\_{end}, & \\text{if } t \\geq T \\end{cases}\\\]
>
> where:
>
> - \\(v\_0\\) is the start\_value
> - \\(v\_{end}\\) is the end\_value
> - \\(T\\) is n\_steps
> - \\(t\\) is the current step count

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Starting parameter value. | *required* |
| `end_value` | `float` | Target parameter value. | *required* |
| `n_steps` | `int` | Number of steps to reach the final value. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If n\_steps is not positive. |

> [!NOTE]
>
> **Linear Decay**
>
> Python
>
> ```python
> scheduler = LinearScheduler(start_value=1.0, end_value=0.0, n_steps=5)
> for i in range(7):  # Go beyond n_steps to see clamping
>     value = scheduler.step()
>     print(f"Step {i+1}: {value:.2f}")
> # Output: 0.80, 0.60, 0.40, 0.20, 0.00, 0.00, 0.00
> ```

> [!TIP]
>
> **Warmup Strategy**
>
> Python
>
> ```python
> warmup_scheduler = LinearScheduler(
>     start_value=0.0, end_value=0.1, n_steps=100
> )
> # Use for learning rate warmup
> for epoch in range(100):
>     lr = warmup_scheduler.step()
>     # Set learning rate in optimizer
> ```

> [!NOTE]
>
> **MCMC Integration**
>
> Python
>
> ```python
> step_scheduler = LinearScheduler(
>     start_value=0.1, end_value=0.001, n_steps=1000
> )
> # Use in MCMC sampler
> sampler = LangevinDynamics(
>     energy_function=energy_fn,
>     step_size=step_scheduler
> )
> ```

### `__init__(start_value, end_value, n_steps)`

Initialize the linear scheduler.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Starting parameter value. | *required* |
| `end_value` | `float` | Target parameter value. | *required* |
| `n_steps` | `int` | Number of steps to reach the final value. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If n\_steps is not positive. |

## `MultiStepScheduler`

Bases: `BaseScheduler`

Scheduler that reduces the parameter value at specific milestone steps.

This scheduler maintains the current value until reaching predefined milestone steps, at which point it multiplies the value by a decay factor (gamma). This creates a step-wise decay pattern commonly used in learning rate scheduling.

> [!NOTE]
>
> **Mathematical Formula**
>
> \\\[v(t) = v\_0 \\times \\gamma^k\\\]
>
> where:
>
> - \\(v\_0\\) is the start\_value
> - \\(\\gamma\\) is the gamma decay factor
> - \\(k\\) is the number of milestones that have been reached by step \\(t\\)

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Initial parameter value. | *required* |
| `milestones` | `List[int]` | List of step numbers at which to apply decay. Must be positive and strictly increasing. | *required* |
| `gamma` | `float` | Multiplicative factor for decay. Defaults to 0.1. | `0.1` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If milestones are not positive or not strictly increasing. |

> [!NOTE]
>
> **Step-wise Learning Rate Decay**
>
> Python
>
> ```python
> scheduler = MultiStepScheduler(
>     start_value=0.1,
>     milestones=[30, 60, 90],
>     gamma=0.1
> )
> # Simulate training steps
> for step in [0, 29, 30, 31, 59, 60, 61, 89, 90, 91]:
>     if step > 0:
>         scheduler.step_count = step
>         value = scheduler._compute_value()
>     else:
>         value = scheduler.get_value()
>     print(f"Step {step}: {value:.4f}")
> # Output shows: 0.1 until step 30, then 0.01, then 0.001 at step 60, etc.
> ```

> [!TIP]
>
> **Different Decay Strategies**
>
> Python
>
> ```python
> # Gentle decay
> gentle_scheduler = MultiStepScheduler(
>     start_value=1.0, milestones=[100, 200], gamma=0.5
> )
>
> # Aggressive decay
> aggressive_scheduler = MultiStepScheduler(
>     start_value=1.0, milestones=[50, 100], gamma=0.01
> )
> ```

> [!NOTE]
>
> **Training Loop Integration**
>
> Python
>
> ```python
> step_scheduler = MultiStepScheduler(
>     start_value=0.01,
>     milestones=[500, 1000, 1500],
>     gamma=0.2
> )
> # In training loop
> for epoch in range(2000):
>     current_step_size = step_scheduler.step()
>     # Use current_step_size in your algorithm
> ```

### `__init__(start_value, milestones, gamma=0.1)`

Initialize the multi-step scheduler.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start_value` | `float` | Initial parameter value. | *required* |
| `milestones` | `List[int]` | List of step numbers at which to apply decay. Must be positive and strictly increasing. | *required* |
| `gamma` | `float` | Multiplicative factor for decay. Defaults to 0.1. | `0.1` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If milestones are not positive or not strictly increasing. |

## `RastriginModel`

Bases: `AnalyticModel`

Energy-based model for the Rastrigin function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `a` | `float` | The `a` parameter of the Rastrigin function. | `10.0` |

## `RosenbrockModel`

Bases: `AnalyticModel`

Energy-based model for the Rosenbrock function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `a` | `float` | The `a` parameter of the Rosenbrock function. | `1.0` |
| `b` | `float` | The `b` parameter of the Rosenbrock function. | `100.0` |

## `Schedulable`

Mixin: add scheduler registration + recursive stepping.

Use alongside `TorchEBMModule` (or any `nn.Module` subclass). The host's MRO must invoke `super().__init__()` so this mixin can initialize the scheduler dict on construction.

### `register_scheduler(name, scheduler)`

Register a scheduler under `name`. Replaces any existing entry.

### `reset_schedulers()`

Reset every scheduler in this module subtree to step 0.

### `step_schedulers()`

Advance every scheduler in this module subtree by one step.

## `StyblinskiTangModel`

Bases: `AnalyticModel`

Energy-based model for the Styblinski-Tang function.

## `TemperatureScheduler`

Bases: `BaseScheduler`

Piecewise-linear temperature schedule \\(\\epsilon(t)\\) for two-regime sampling.

Implements the Energy Matching temperature profile (Balcerak et al., 2025, arXiv:2504.10612): zero temperature during the transport regime, a linear ramp near the data, and a constant Boltzmann temperature afterwards.

> [!NOTE]
>
> **Mathematical Formula**
>
> \\\[\\epsilon(t) = \\begin{cases} 0, & \\text{if } t \< \\tau^\* \\\\ \\epsilon\_{max} \\frac{t - \\tau^\*}{1 - \\tau^\*}, & \\text{if } \\tau^\* \\leq t \< 1 \\\\ \\epsilon\_{max}, & \\text{if } t \\geq 1 \\end{cases}\\\]
>
> The scheduler maps its step count to virtual time \\(t = t\_{start} + (t\_{end} - t\_{start}) \\min(n, N)/N\\) where \\(N\\) is `n_steps`, then returns \\(\\sqrt{\\epsilon(t)}\\) (default) or \\(\\epsilon(t)\\).

With `sqrt=True` the returned value can be passed as the `noise_scale` of `LangevinDynamics`: the integrator noise is `noise_scale * sqrt(2 * step_size)`, so the update noise becomes the paper's \\(\\sqrt{2 \\epsilon(t) \\Delta t}\\, \\eta\\). Use `sqrt=False` for the raw temperature (e.g. as an interaction strength or for logging).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `epsilon_max` | `float` | Plateau temperature \\(\\epsilon\_{max}\\). Must be \>= 0. | *required* |
| `tau_star` | `float` | Transport/diffusion switch time \\(\\tau^\*\\) in \[0, 1). | `0.8` |
| `n_steps` | `int` | Steps from `t_start` to `t_end`; the end value is kept afterwards. | `200` |
| `t_start` | `float` | Virtual time at step 0. | `0.0` |
| `t_end` | `float` | Virtual time at step `n_steps`. May exceed 1 for equilibration (e.g. inference with total time \\(T \> 1\\)). | `1.0` |
| `sqrt` | `bool` | Return \\(\\sqrt{\\epsilon(t)}\\) if True (noise\_scale semantics), else \\(\\epsilon(t)\\). | `True` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `epsilon_max < 0`, `tau_star` not in \[0, 1), `n_steps <= 0`, or `t_end < t_start`. |

> [!NOTE]
>
> **Energy Matching generation (one SDE pass)**
>
> \\(T = 3.25\\) with \\(dt = 0.01\\) gives 325 steps: noise-free below \\(\\tau^\*\\), Langevin above.
>
> Python
>
> ```python
> from torchebm.core import TemperatureScheduler
> from torchebm.samplers import LangevinDynamics
>
> temp = TemperatureScheduler(
>     epsilon_max=0.15, tau_star=0.8, n_steps=325, t_end=3.25
> )
> sampler = LangevinDynamics(step_size=0.01, noise_scale=temp)
> samples = sampler(model, torch.randn(1000, 2), n_steps=325)
> ```

### `__init__(epsilon_max, tau_star=0.8, n_steps=200, t_start=0.0, t_end=1.0, sqrt=True)`

Initialize the temperature scheduler.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `epsilon_max` | `float` | Plateau temperature. Must be \>= 0. | *required* |
| `tau_star` | `float` | Switch time in \[0, 1). | `0.8` |
| `n_steps` | `int` | Steps from `t_start` to `t_end`. | `200` |
| `t_start` | `float` | Virtual time at step 0. | `0.0` |
| `t_end` | `float` | Virtual time at step `n_steps`. | `1.0` |
| `sqrt` | `bool` | Return sqrt(epsilon) if True, else epsilon. | `True` |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | On invalid arguments (see class docstring). |

### `epsilon_at(t)`

Evaluate the raw temperature \\(\\epsilon(t)\\) at one or more virtual times.

## `TorchEBMModule`

Bases: `Module`

Base `nn.Module` with cached, parameter-derived device/dtype access.

### `autocast_context()`

Return an autocast context if mixed precision is enabled, else `nullcontext`.

### `setup_mixed_precision(use_mixed_precision, amp_dtype=torch.float16)`

Configure autocast for `autocast_context()`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `use_mixed_precision` | `bool` | Enable autocast. | *required* |
| `amp_dtype` | `dtype` | Autocast dtype (`torch.float16` default, `torch.bfloat16` supported). | `float16` |

## `WarmupScheduler`

Bases: `BaseScheduler`

Scheduler that combines linear warmup with another scheduler.

This scheduler implements a two-phase approach: first, it linearly increases the parameter value from a small initial value to the target value over a warmup period, then it follows the schedule defined by the main scheduler. Warmup is commonly used in deep learning to stabilize training in the initial phases.

> [!NOTE]
>
> **Mathematical Formula**
>
> \\\[v(t) = \\begin{cases} v\_{init} + (v\_{target} - v\_{init}) \\times \\frac{t}{T\_{warmup}}, & \\text{if } t \< T\_{warmup} \\\\ \\text{main\\\_scheduler}(t - T\_{warmup}), & \\text{if } t \\geq T\_{warmup} \\end{cases}\\\]
>
> where:
>
> - \\(v\_{init} = v\_{target} \\times \\text{warmup\\\_init\\\_factor}\\)
> - \\(v\_{target}\\) is the main scheduler's start\_value
> - \\(T\_{warmup}\\) is warmup\_steps
> - \\(t\\) is the current step count

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `main_scheduler` | `BaseScheduler` | The scheduler to use after warmup. | *required* |
| `warmup_steps` | `int` | Number of warmup steps. | *required* |
| `warmup_init_factor` | `float` | Factor to determine initial warmup value. Defaults to 0.01. | `0.01` |

> [!NOTE]
>
> **Learning Rate Warmup + Cosine Annealing**
>
> Python
>
> ```python
> main_scheduler = CosineScheduler(
>     start_value=0.1, end_value=0.001, n_steps=1000
> )
> warmup_scheduler = WarmupScheduler(
>     main_scheduler=main_scheduler,
>     warmup_steps=100,
>     warmup_init_factor=0.01
> )
>
> # First 100 steps: linear warmup from 0.001 to 0.1
> # Next 1000 steps: cosine annealing from 0.1 to 0.001
> for i in range(10):
>     value = warmup_scheduler.step()
>     print(f"Warmup step {i+1}: {value:.6f}")
> ```

> [!TIP]
>
> **MCMC Sampling with Warmup**
>
> Python
>
> ```python
> decay_scheduler = ExponentialDecayScheduler(
>     start_value=0.05, decay_rate=0.999, min_value=0.001
> )
> step_scheduler = WarmupScheduler(
>     main_scheduler=decay_scheduler,
>     warmup_steps=50,
>     warmup_init_factor=0.1
> )
>
> sampler = LangevinDynamics(
>     energy_function=energy_fn,
>     step_size=step_scheduler
> )
> ```

> [!NOTE]
>
> **Noise Scale Warmup**
>
> Python
>
> ```python
> linear_scheduler = LinearScheduler(
>     start_value=1.0, end_value=0.01, n_steps=500
> )
> noise_scheduler = WarmupScheduler(
>     main_scheduler=linear_scheduler,
>     warmup_steps=25,
>     warmup_init_factor=0.05
> )
> ```

### `__init__(main_scheduler, warmup_steps, warmup_init_factor=0.01)`

Initialize the warmup scheduler.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `main_scheduler` | `BaseScheduler` | The scheduler to use after warmup. | *required* |
| `warmup_steps` | `int` | Number of warmup steps. | *required* |
| `warmup_init_factor` | `float` | Factor to determine initial warmup value. The initial value will be main\_scheduler.start\_value \* warmup\_init\_factor. Defaults to 0.01. | `0.01` |

### `step()`

Advance one step, driving the main scheduler in lockstep post-warmup.

## `expand_t_like_x(t, x)`

Expand time tensor to match spatial dimensions of x.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `t` | `Tensor` | Time tensor of shape (batch\_size,). | *required* |
| `x` | `Tensor` | Reference tensor of shape (batch\_size, ...). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Tensor` | Time tensor expanded to shape (batch\_size, 1, 1, ...). |

## `warn_once(key, message, category=DeprecationWarning, stacklevel=3)`

Emit a warning at most once per process, keyed by `key`.

Deprecation paths on hot code (per-step sampler loops, per-batch losses) must not call `warnings.warn` every iteration: even when the filter shows a warning only once, the per-call filter processing adds avoidable overhead. This guard skips the call entirely after the first hit.
