r"""Flow Matching (FM) loss.

Standard conditional flow matching: regress a time-conditioned velocity field
onto the interpolant velocity,

\[
L_{FM} = \|v_\theta(x_t, t) - u_t\|^2, \qquad
x_t, u_t = \mathrm{interpolant}(x_0, x_1, t)
\]

with \(x_0\) noise (or any source batch) and \(x_1\) data. Sampling integrates
the learned velocity forward with `FlowSampler` (no ``negate_velocity``).

Relation to Equilibrium Matching: ``negate_velocity=True`` regresses onto
\(-u_t\), which is exactly ``EquilibriumMatchingLoss(ct="constant",
target_multiplier=1, time_invariant=False)``. The field-sign and time-input
conventions of both losses are tabulated in ``docs/concepts/training.md``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Optional, Union

import torch
from torch import nn

from torchebm.core import BaseCoupling, BaseInterpolant, BaseScheduler
from torchebm.core.base_loss import BaseInterpolantLoss
from torchebm.losses.functional import flow_matching_loss
from torchebm._deprecation import declare_deprecation

_MODEL_BOUND_DEPRECATION = declare_deprecation(
    module=__name__,
    name="model-bound FlowMatchingLoss",
    since="0.9.0",
    deprecated_on="2026-09-29",
    until="0.12.0",
    grace_months=4,
    replacement="FlowMatchingLoss() on model outputs",
    message=(
        "FlowMatchingLoss(model=...) is deprecated: build the path in the "
        "training loop and use FlowMatchingLoss()(model(x_t, t), u_t) instead."
    ),
    removal=(
        "the model argument, _legacy_forward, compute_loss, training_losses, "
        "negate_velocity and the interpolant, coupling and time-sampling "
        "arguments of FlowMatchingLoss"
    ),
)


class FlowMatchingLoss(BaseInterpolantLoss):
    r"""Conditional Flow Matching training loss.

    Built without ``model``, the loss acts on model outputs,
    ``loss = loss_fn(model(x_t, t), u_t)``, with ``x_t, u_t`` from an
    interpolant and ``reduction`` as in `torch.nn`; only ``target_multiplier``
    and ``reduction`` apply.
    Built with ``model`` (deprecated), it runs the training step itself as
    described below.

    Trains ``model(x_t, t, **model_kwargs)`` to predict the interpolant
    velocity \(u_t\). The model receives the true training time (unlike
    `EquilibriumMatchingLoss`, whose field is time-invariant by default).

    Args:
        model: Neural network predicting velocity, called as ``model(x, t)``.
        interpolant: Interpolant name (e.g. 'linear', 'cosine', 'vp') or
            BaseInterpolant instance.
        coupling: Minibatch coupling: a name ('independent' (default,
            identity), 'ot'/'exact_ot', 'sinkhorn', ...) or a BaseCoupling
            instance. Pairs the source and target batches before
            interpolation; per-pair weights are honored in the reduction.
        train_eps: Epsilon for training time interval stability.
        t_sampler: Training-time distribution: 'uniform' (default),
            'lognormal' (EDM timestep skew), or a callable
            ``(batch, *, device, dtype, generator) -> t``.
        t_p_mean: Lognormal skew location $p_{mean}$. Default: -1.2.
        t_p_std: Lognormal skew scale $p_{std}$, positive. Default: 1.2.
        loss_weight_fn: Optional per-timestep weight hook ``t -> w(t)``
            multiplied into the per-sample loss.
        negate_velocity: Regress onto \(-u_t\) (data -> noise) instead of
            \(u_t\), the sign of the deprecated model-bound
            `EquilibriumMatchingLoss` and of `EqMEnergy`. Sample it with
            ``FlowSampler(negate_velocity=True)``. Mirrors the sampler flag of
            the same name. Default False.
        target_multiplier: Target multiplier \(\lambda\): the velocity is
            trained toward \(\lambda u_t\) and sampled with
            ``FlowSampler(target_multiplier=...)``. Default 1.
        dtype: Data type for computations.
        device: Device for computations.

    Example:
        SiT-XL/2 (Ma et al., 2024) on ImageNet 256: ``x1`` are SD-VAE latents
        scaled by 0.18215, ``y`` their labels, batches of 256; sampling uses
        the reference dopri5 ODE solver and guidance 1.5 on the first three
        latent channels.

        ```python
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        from torchebm.interpolants import LinearInterpolant
        from torchebm.losses import FlowMatchingLoss
        from torchebm.models import ClassifierFreeGuidance, dit_xl_2
        from torchebm.samplers import FlowSampler

        model = dit_xl_2(
            input_size=32, in_channels=4, num_classes=1000, class_dropout_prob=0.1
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9999))
        path, loss_fn = LinearInterpolant(), FlowMatchingLoss()

        x0, t = torch.randn_like(x1), torch.rand(len(x1))
        x_t, u_t = path(x0, x1, t)
        loss = loss_fn(model(x_t, t, y=y), u_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema.update_parameters(model)

        guided = ClassifierFreeGuidance(
            ema.module.eval(), guidance_scale=1.5, null_condition=1000, guide_channels=3
        )
        samples = FlowSampler()(guided, torch.randn(64, 4, 32, 32), model_kwargs={"y": y})
        ```
    """

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        interpolant: Union[str, BaseInterpolant] = "linear",
        coupling: Union[str, BaseCoupling, None] = None,
        train_eps: Union[float, BaseScheduler] = 0.0,
        t_sampler: Union[
            Literal["uniform", "lognormal"],
            Callable[..., torch.Tensor],
        ] = "uniform",
        t_p_mean: float = -1.2,
        t_p_std: float = 1.2,
        loss_weight_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        negate_velocity: bool = False,
        target_multiplier: float = 1.0,
        dtype: torch.dtype = torch.float32,
        device: Optional[Union[str, torch.device]] = None,
        *args,
        **kwargs,
    ):
        super().__init__(
            interpolant=interpolant,
            coupling=coupling,
            train_eps=train_eps,
            t_sampler=t_sampler,
            t_p_mean=t_p_mean,
            t_p_std=t_p_std,
            loss_weight_fn=loss_weight_fn,
            dtype=dtype,
            device=device,
            *args,
            **kwargs,
        )
        self.model = model
        self.negate_velocity = bool(negate_velocity)
        self.target_multiplier = float(target_multiplier)
        if model is not None:
            _MODEL_BOUND_DEPRECATION.warn()

    def _probe_forward(self, px: torch.Tensor, pmk: dict) -> torch.Tensor:
        r"""Field convention for the conditioning probe: fixed mid-path time."""
        t = torch.full((px.shape[0],), 0.5, device=px.device, dtype=px.dtype)
        return self.model(px, t, **pmk)

    def forward(
        self,
        input: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""Flow matching loss on a predicted velocity.

        Args:
            input: Predicted velocity \(v_\theta(x_t, t)\), shape (batch_size, ...).
            target: Path velocity \(u_t\), same shape.
            weight: Per-sample weight, shape (batch_size,).
            **kwargs: Arguments of the deprecated model-bound mode.

        Returns:
            Scalar loss, or shape (batch_size,) for ``reduction="none"``.
        """
        if self.model is not None:
            return self._legacy_forward(input, **kwargs)
        if target is None:
            raise TypeError("FlowMatchingLoss() takes (input, target[, weight])")
        if self.target_multiplier != 1.0:
            target = self.target_multiplier * target
        return flow_matching_loss(
            input, target, weight=weight, reduction=self.reduction
        )

    def _legacy_forward(
        self,
        x: torch.Tensor,
        *args,
        y: Optional[torch.Tensor] = None,
        x0: Optional[torch.Tensor] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        r"""Compute the FM loss (nn.Module interface).

        Args:
            x: Data samples of shape (batch_size, ...).
            *args: Additional positional arguments.
            y: Optional conditioning tensor forwarded to the model; shorthand
                for ``model_kwargs={'y': y}``.
            x0: Optional source samples of shape (batch_size, ...). Defaults to
                standard Gaussian noise.
            model_kwargs: Conditioning arguments forwarded to the model.

        Returns:
            Scalar loss value.
        """
        model_kwargs = self._merge_condition(model_kwargs, y)
        if (x.device != self.device) or (x.dtype != self.dtype):
            x = x.to(device=self.device, dtype=self.dtype)

        with self.autocast_context():
            loss = self.compute_loss(
                x, *args, x0=x0, model_kwargs=model_kwargs, generator=generator
            )
        return loss

    def training_losses(
        self,
        x1: torch.Tensor,
        model_kwargs: Optional[Dict[str, Any]] = None,
        x0: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        r"""Compute training losses with detailed outputs.

        Args:
            x1: Data samples of shape (batch_size, ...).
            model_kwargs: Conditioning forwarded to the model.
            x0: Optional source samples; standard Gaussian noise when None.
                Paired against ``x1`` by the configured coupling.
            generator: RNG for the source draw, the coupling and the time
                sampling; the global RNG when ``None``.

        Returns:
            Dictionary with 'loss' (per-sample), 'pred', and 'weights'
            (per-pair coupling weights or None).
        """
        if model_kwargs is None:
            model_kwargs = {}

        x1 = x1.to(device=self.device, dtype=self.dtype)
        batch = x1.shape[0]

        if x0 is None:
            x0 = torch.randn_like(x1, generator=generator)
        else:
            x0 = x0.to(device=self.device, dtype=self.dtype)
            if x0.shape != x1.shape:
                raise ValueError(
                    f"x0 shape {tuple(x0.shape)} must match x1 shape {tuple(x1.shape)}"
                )

        coupled = self.coupling(x0, x1, generator=generator, **model_kwargs)
        x0, x1 = coupled

        t = self._sample_t(batch, generator)
        xt, ut = self.interpolant.interpolate(x0, x1, t)
        target = -ut if self.negate_velocity else ut

        with self.autocast_context():
            pred = self.model(xt, t, **model_kwargs)
        if isinstance(pred, tuple):
            pred = pred[0]

        weight = self.loss_weight_fn(t) if self.loss_weight_fn is not None else None
        loss = flow_matching_loss(pred, target, weight=weight, reduction="none")

        return {"loss": loss, "pred": pred, "weights": coupled.weights}

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"interpolant={type(self.interpolant).__name__}, "
            f"coupling={type(self.coupling).__name__}, "
            f"t_sampler={self.t_sampler!r}, "
            f"negate_velocity={self.negate_velocity})"
        )


__all__ = ["FlowMatchingLoss"]
