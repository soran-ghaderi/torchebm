r"""Schedulable mixin: uniform parameter scheduling for `nn.Module` subtrees.

Adds `register_scheduler` / `get_scheduled_value` / `step_schedulers` /
`reset_schedulers` and the `_register_param` helper. Constants are wrapped in
`ConstantScheduler`. Subclasses list parameters that accept per-sample values
in `_per_sample_params`.

`step_schedulers` and `reset_schedulers` traverse the host's `nn.Module`
subtree via `nn.Module.apply`, so a trainer can advance every scheduler in a
loss + sampler + integrator pipeline by calling once on the root.
"""

from typing import Callable, Dict, Union

import torch

from torchebm.core.base_scheduler import BaseScheduler, ConstantScheduler


class Schedulable:
    r"""Mixin: add scheduler registration + recursive stepping.

    Use alongside `TorchEBMModule` (or any `nn.Module` subclass). The host's
    MRO must invoke `super().__init__()` so this mixin can initialize the
    scheduler dict on construction.
    """

    _per_sample_params: frozenset[str] = frozenset()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.schedulers: Dict[str, BaseScheduler] = {}

    def register_scheduler(self, name: str, scheduler: BaseScheduler) -> None:
        r"""Register a scheduler under `name`. Replaces any existing entry."""
        if name not in self._per_sample_params and isinstance(
            scheduler.start_value, torch.Tensor
        ):
            raise TypeError(f"{name} requires a scalar scheduler")
        self.schedulers[name] = scheduler

    def _register_param(
        self,
        name: str,
        value: Union[float, torch.Tensor, BaseScheduler],
        *,
        positive: bool = False,
    ) -> None:
        r"""Register a scheduler or validate a constant once at construction."""
        if isinstance(value, BaseScheduler):
            self.register_scheduler(name, value)
            return
        if torch.is_tensor(value) and name not in self._per_sample_params:
            if value.numel() != 1:
                raise TypeError(f"{name} requires a scalar value")
            value = float(value)
        if torch.is_tensor(value):
            if value.ndim > 1:
                raise ValueError(
                    f"{name} tensor must have shape (batch_size,), "
                    f"got {tuple(value.shape)}"
                )
            if positive and not (value > 0).all():
                raise ValueError(f"{name} entries must be positive")
        elif positive and value <= 0:
            raise ValueError(f"{name} must be positive")
        self.schedulers[name] = ConstantScheduler(value)

    def get_schedulers(self) -> Dict[str, BaseScheduler]:
        return self.schedulers

    def get_scheduled_value(self, name: str) -> float | torch.Tensor:
        if name not in self.schedulers:
            raise KeyError(f"No scheduler registered for parameter '{name}'")
        value = self.schedulers[name].get_value()
        if isinstance(value, torch.Tensor) and name not in self._per_sample_params:
            raise TypeError(f"{name} requires a scalar scheduler")
        return value

    def _schedule_fn(
        self, name: str, x: torch.Tensor
    ) -> Callable[[], float | torch.Tensor]:
        r"""Bind a per-sample schedule to a batch, moving constant tensors once."""
        scheduler = self.schedulers[name]
        if type(scheduler) is ConstantScheduler:
            value = scheduler.get_value()
            if isinstance(value, torch.Tensor):
                scale = value.to(x)
                return lambda: scale
        return scheduler.get_value

    def step_schedulers(self) -> None:
        r"""Advance every scheduler in this module subtree by one step."""
        def _step(m):
            if isinstance(m, Schedulable):
                for s in m.schedulers.values():
                    s.step()
        # `apply` is an nn.Module method; the host class must inherit from nn.Module.
        self.apply(_step)

    def reset_schedulers(self) -> None:
        r"""Reset every scheduler in this module subtree to step 0."""
        def _reset(m):
            if isinstance(m, Schedulable):
                for s in m.schedulers.values():
                    s.reset()
        self.apply(_reset)
