r"""Langevin Dynamics Sampler Module."""

from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import nn

from torchebm._deprecation import declare_deprecation
from torchebm.core import (
    BaseModel,
    BaseSampler,
    BaseScheduler,
    BaseSDERungeKuttaIntegrator,
)
from torchebm.integrators.integrator_utils import resolve_integrator

_MODEL_BOUND_DEPRECATION = declare_deprecation(
    module=__name__,
    name="model-bound LangevinDynamics",
    since="0.9.0",
    deprecated_on="2026-09-29",
    until="0.12.0",
    grace_months=4,
    replacement="LangevinDynamics(...)(model, x, n_steps=...)",
    message=(
        "LangevinDynamics(model=...) and sample() are deprecated: construct the "
        "sampler without a model and call sampler(model, x, ...)."
    ),
    removal=(
        "the model argument, sample and _require_model, and the model field of "
        "__repr__ in LangevinDynamics"
    ),
)


class _ConstantTensorScheduler(BaseScheduler):
    r"""Constant schedule for a tensor, which `ConstantScheduler` rejects."""

    def __init__(self, value: torch.Tensor):
        super().__init__(0.0)
        self.start_value = self.current_value = value

    def _compute_value(self) -> torch.Tensor:
        return self.start_value


class LangevinDynamics(BaseSampler):
    r"""
    Langevin Dynamics sampler.

    Update rule:

    \[
    x_{t+1} = x_t - \eta \nabla_x U(x_t) + \sqrt{2\eta} \epsilon_t
    \]

    Called as ``sampler(model, x, n_steps=...)``, the model giving
    the score \(-\nabla_x U\) that the configured integrator drifts along; see
    `BaseSampler`.

    Args:
        model: Deprecated. Energy-based model sampled by `sample()`; construct
            without it and call ``sampler(model, x, ...)``.
        step_size: Step size for gradient descent. Float or `BaseScheduler`.
        noise_scale: Scale of Gaussian noise injection. Float, `BaseScheduler`,
            or a tensor of shape (batch_size,) giving each sample its own
            scale. A `BaseScheduler` may also return such a tensor.
        decay: Damping coefficient (not supported).
        clamp: Optional (min, max) bounds applied to the state after every
            step. Standard stabilization for image-space EBMs (e.g. [-1, 1]).
        dtype: Data type for computations.
        device: Device for computations.
        integrator: SDE integrator used for the update. `None` (default)
            uses `EulerMaruyamaIntegrator`; a registry name (e.g.
            `"heun"`) constructs that integrator with defaults; a
            `BaseSDERungeKuttaIntegrator` instance is used as-is and must
            match the sampler's device/dtype.

    Example:
        SGLD as in JEM (Grathwohl et al., 2020): step 1 and noise std 0.01
        (``noise_scale`` times \(\sqrt{2\eta}\)), 20 steps from U(-1, 1) on
        CIFAR-10 images:

        ```python
        from torchebm.samplers import LangevinDynamics

        sampler = LangevinDynamics(step_size=1.0, noise_scale=0.01 / 2**0.5)
        x = torch.empty(64, 3, 32, 32).uniform_(-1, 1)
        samples = sampler(model, x, n_steps=20)
        ```
    """

    def __init__(
        self,
        model: Optional[BaseModel] = None,
        step_size: Union[float, BaseScheduler] = 1e-3,
        noise_scale: Union[float, torch.Tensor, BaseScheduler] = 1.0,
        decay: float = 0.0,
        clamp: Optional[Tuple[float, float]] = None,
        dtype: torch.dtype = torch.float32,
        device: Optional[Union[str, torch.device]] = None,
        integrator: Union[str, BaseSDERungeKuttaIntegrator, None] = None,
    ):
        super().__init__(model=model, dtype=dtype, device=device)
        if model is not None:
            _MODEL_BOUND_DEPRECATION.warn()

        self._register_param("step_size", step_size, positive=True)
        if torch.is_tensor(noise_scale):
            if noise_scale.ndim > 1 or not (noise_scale > 0).all():
                raise ValueError(
                    "noise_scale tensor must have shape (batch_size,) and positive "
                    f"entries, got shape {tuple(noise_scale.shape)}"
                )
            noise_scale = _ConstantTensorScheduler(
                noise_scale.detach().clone().to(self.device)
            )
        self._register_param("noise_scale", noise_scale, positive=True)

        if clamp is not None and clamp[0] >= clamp[1]:
            raise ValueError(f"clamp min must be < max, got {clamp}")
        self.clamp = clamp
        self.decay = decay
        self.integrator = resolve_integrator(
            integrator,
            default="euler_maruyama",
            family=BaseSDERungeKuttaIntegrator,
            owner="LangevinDynamics",
            device=self.device,
            dtype=self.dtype,
        )

    def _noise_scale(self, x: torch.Tensor) -> Union[float, torch.Tensor]:
        r"""Current `noise_scale`, a tensor being shaped to broadcast over `x`."""
        scale = self.get_scheduled_value("noise_scale")
        if not torch.is_tensor(scale):
            return scale
        if scale.ndim > 1 or scale.numel() not in (1, x.shape[0]):
            raise ValueError(
                f"noise_scale tensor must have shape ({x.shape[0]},) to match the "
                f"batch of x, got {tuple(scale.shape)}"
            )
        return scale.to(x.device, x.dtype).view(-1, *([1] * (x.ndim - 1)))

    @torch.no_grad()
    def forward(
        self,
        model: nn.Module,
        x: torch.Tensor,
        *,
        n_steps: int = 50,
        generator: Optional[torch.Generator] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        r"""Run `n_steps` Langevin updates of `model` from `x`; see
        `BaseSampler.forward` for the arguments."""
        score = self._model_fn(model, model_kwargs)
        self.reset_schedulers(model)
        trajectory = None
        if return_trajectory:
            trajectory = x.new_empty((x.shape[0], n_steps, *x.shape[1:]))
        for i in range(n_steps):
            x = self.integrator.step(
                state={"x": x},
                step_size=self.get_scheduled_value("step_size"),
                noise_scale=self._noise_scale(x),
                drift=score,
                generator=generator,
            )["x"]
            if self.clamp is not None:
                x = x.clamp_(*self.clamp)
            self.step_schedulers(model)
            if trajectory is not None:
                trajectory[:, i] = x
        return x if trajectory is None else trajectory

    @torch.no_grad()
    def sample(
        self,
        x: Optional[torch.Tensor] = None,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        n_steps: int = 100,
        n_samples: int = 1,
        thin: int = 1,
        return_trajectory: bool = False,
        return_diagnostics: bool = False,
        reset_schedulers: bool = True,
        *,
        y: Optional[torch.Tensor] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        r"""Generate samples via Langevin dynamics.

        Args:
            x: Initial state. If `None`, samples from `N(0, I)`.
            dim: State dimension (int) or shape (tuple), used when `x is None`.
            n_steps: Number of MCMC steps to perform.
            n_samples: Number of parallel chains to generate.
            thin: Keep every `thin`-th sample. Final stored length is
                `n_steps // thin`. Must be `>= 1`.
            return_trajectory: If True, return the full kept trajectory of shape
                `[n_samples, n_steps // thin, *data_shape]`.
            return_diagnostics: If True, also return a dict with keys
                ``"mean"`` (`[n_kept, *data_shape]`), ``"var"``
                (`[n_kept, *data_shape]`), and ``"energy"`` (`[n_kept]`).
            reset_schedulers: If True (default), reset registered schedulers.
            y: Optional conditioning tensor forwarded to the model; shorthand
                for ``model_kwargs={'y': y}``.
            model_kwargs: Conditioning arguments (e.g. class labels) forwarded to
                the model at every step. Normalized to the sampler device once at
                entry; ``None`` (default) is the exact unconditional path.
            generator: RNG for the initial state and the per-step Langevin
                noise; the global RNG when ``None``.

        Returns:
            Sample tensor (or trajectory if `return_trajectory=True`),
            optionally paired with the diagnostics dict.

        Raises:
            ValueError: If `thin < 1`, or if `x` and `dim` are both `None`.
        """
        self._require_model()
        if thin < 1:
            raise ValueError("thin must be >= 1")
        if reset_schedulers:
            self.reset_schedulers()

        x = self._init_state(x, dim, n_samples, generator)
        model_kwargs = self._prepare_model_kwargs(
            self._merge_condition(model_kwargs, y)
        )
        n_samples = x.shape[0]
        data_shape = x.shape[1:]

        n_kept = n_steps // thin

        if return_trajectory:
            trajectory = torch.empty(
                (n_samples, n_kept, *data_shape), dtype=self.dtype, device=self.device
            )

        diagnostics: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            diagnostics = {
                "mean": torch.empty(
                    n_kept, *data_shape, dtype=self.dtype, device=self.device
                ),
                "var": torch.empty(
                    n_kept, *data_shape, dtype=self.dtype, device=self.device
                ),
                "energy": torch.empty(n_kept, dtype=self.dtype, device=self.device),
            }

        drift = lambda x_, t_: -self._model_gradient(x_, model_kwargs)
        keep_idx = 0
        with self.autocast_context():
            for i in range(n_steps):
                state = {"x": x}
                x = self.integrator.step(
                    state=state,
                    step_size=self.get_scheduled_value("step_size"),
                    noise_scale=self._noise_scale(x),
                    drift=drift,
                    generator=generator,
                )["x"]
                if self.clamp is not None:
                    x = x.clamp_(*self.clamp)
                self.step_schedulers()

                if (i + 1) % thin == 0:
                    if return_trajectory:
                        trajectory[:, keep_idx] = x
                    if return_diagnostics:
                        if n_samples > 1:
                            diagnostics["mean"][keep_idx] = x.mean(dim=0)
                            diagnostics["var"][keep_idx] = x.var(
                                dim=0, unbiased=False
                            ).clamp_(min=1e-10, max=1e10)
                        else:
                            diagnostics["mean"][keep_idx] = x.squeeze(0)
                            diagnostics["var"][keep_idx].zero_()
                        diagnostics["energy"][keep_idx] = self._model_energy(
                            x, model_kwargs
                        ).mean()
                    keep_idx += 1

        output = trajectory if return_trajectory else x
        return (output, diagnostics) if return_diagnostics else output

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model={type(self.model).__name__}, "
            f"step_size={self.get_scheduled_value('step_size')}, "
            f"noise_scale={self.get_scheduled_value('noise_scale')}, "
            f"integrator={type(self.integrator).__name__})"
        )
