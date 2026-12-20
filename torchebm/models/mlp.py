from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn

from torchebm.models.backbone import _ConditionalBackbone, _xavier_linear_init
from torchebm.models.components import AdaLNZeroLinearHead, AdaLNZeroMLPBlock

_CONDITIONING_KINDS = ("adaln_zero", "concat")


class TimeConditionedMLP(_ConditionalBackbone):
    r"""Conditioned MLP backbone for low-dimensional data.

    Maps ``(B, in_dim)`` to ``(B, out_dim)`` under the library's
    ``model(x, t, y=)`` convention, sharing `DiT`'s conditioning semantics:
    the vector \(c\) is the sum of the embeddings of whichever of ``t``,
    ``y``, and ``cond`` are given, both embedders are pluggable, and
    ``num_classes`` always allocates the null label row (id ``num_classes``)
    for classifier-free guidance.

    Two conditioning mechanisms:

    - ``"adaln_zero"`` (default): a stem Linear into ``hidden_dim``,
      ``depth`` residual blocks
      \(h \leftarrow h + g \odot \mathrm{MLP}(\mathrm{LN}(h)(1+s) + b)\)
      with shift/scale/gate derived from \(c\), and an adaLN-Zero linear
      head. This is the DiT conditioning mechanism and its initialization
      scheme on a vector stream: Xavier-uniform Linears with zero biases,
      std-0.02 default embedders, zero-initialized modulations and head, so
      the output is exactly zero at initialization.
    - ``"concat"``: \([x \,\Vert\, c]\) through ``depth`` hidden layers, the
      hand-rolled tutorial baseline. Weights keep PyTorch's default
      initialization (only the default embedders get the std-0.02 scheme).

    ``cond_dim=0`` (concat only) builds an unconditional, time-invariant
    field: ``t`` is accepted and ignored, which is the Equilibrium Matching
    model convention, while explicit ``y``/``cond`` raise.

    Args:
        in_dim: Input feature width.
        out_dim: Output width. ``None`` (default) matches ``in_dim`` (the
            vector-field convention).
        hidden_dim: Width of the hidden stream.
        depth: Number of residual blocks (``"adaln_zero"``) or hidden layers
            (``"concat"``).
        conditioning: ``"adaln_zero"`` or ``"concat"``.
        mlp_ratio: Expansion ratio inside each residual block. ``None``
            (default) means 4.0; setting it with ``"concat"`` raises, the
            argument does not apply there.
        activation: Callable producing an activation module (e.g.
            ``nn.SiLU``). ``None`` (default) selects the mode default:
            tanh-approximated GELU for ``"adaln_zero"`` (DiT parity), SiLU
            for ``"concat"``.
        cond_dim: Width of the conditioning vector. ``None`` (default) uses
            ``hidden_dim``; 0 disables conditioning (``"concat"`` only).
        num_classes: Enables the built-in label embedder (plus null row).
        class_dropout_prob: Model-side classifier-free label dropout.
            Requires ``num_classes``.
        t_embedder: Module mapping ``(B,)`` timesteps to ``(B, cond_dim)``.
            ``None`` builds an `MLPTimestepEmbedder`.
        y_embedder: Module mapping labels to ``(B, cond_dim)``. Mutually
            exclusive with ``num_classes``/``class_dropout_prob``.
        dt_embedder: Module mapping ``(B,)`` intervals \(t - s\) to
            ``(B, cond_dim)`` for the two-time prediction types. ``None``
            (default) builds an `MLPTimestepEmbedder` when ``prediction_type``
            is ``"average_velocity"`` or ``"flow_map"``, and nothing otherwise.
        guidance_conditioning: Guidance inputs of ``forward``: ``None``
            (default) for none, ``"scale"`` for ``guidance_scale``, or
            ``"scale_and_interval"`` for ``guidance_scale`` and
            ``guidance_interval``, as in `DiT`.
        guidance_embedder: Module mapping ``(B,)`` guidance scales to
            ``(B, cond_dim)``. ``None`` (default) embeds \(1 - 1/\omega\)
            with an `MLPTimestepEmbedder`. Requires ``guidance_conditioning``.
        time_invariant: Pin ``t`` to zero on every call, the Equilibrium
            Matching model convention; labels and ``cond`` still apply. A
            two-time model embeds \(t - s\) only, as Improved MeanFlow does.
        max_time: Clamp ``t`` to at most this value on every call, the
            mixed-field matching model convention: with ``max_time=a`` the
            time input is \(\min(t, a)\), so the model is time-invariant
            above \(a\). One-time models only.
        prediction_type: What ``forward`` returns: ``"velocity"`` (default),
            ``"score"``, or ``"epsilon"``, a declaration for consumers that
            leaves the computation unchanged; or a two-time output,
            ``"average_velocity"`` \(u(x_s, s, t)\) or ``"flow_map"``
            \(F(x_s, s, t) = x_s + (t - s)\, u(x_s, s, t)\), which adds
            ``dt_embedder`` and requires ``s=`` and ``t`` on every call.
            ``"flow_map"`` requires ``out_dim == in_dim``.

    Example:
        ```python
        from torchebm.losses import FlowMatchingLoss
        from torchebm.models import TimeConditionedMLP

        model = TimeConditionedMLP(in_dim=2)
        loss_fn = FlowMatchingLoss()
        loss = loss_fn(model(x_t, t), u_t)
        ```
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: Optional[int] = None,
        hidden_dim: int = 256,
        depth: int = 3,
        conditioning: str = "adaln_zero",
        mlp_ratio: Optional[float] = None,
        activation: Optional[Callable[[], nn.Module]] = None,
        cond_dim: Optional[int] = None,
        num_classes: Optional[int] = None,
        class_dropout_prob: float = 0.0,
        t_embedder: Optional[nn.Module] = None,
        y_embedder: Optional[nn.Module] = None,
        dt_embedder: Optional[nn.Module] = None,
        guidance_conditioning: Optional[str] = None,
        guidance_embedder: Optional[nn.Module] = None,
        time_invariant: bool = False,
        max_time: Optional[float] = None,
        prediction_type: str = "velocity",
    ):
        if in_dim <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if depth < 1:
            raise ValueError(f"depth must be at least 1, got {depth}")
        if conditioning not in _CONDITIONING_KINDS:
            raise ValueError(
                f"conditioning must be one of {_CONDITIONING_KINDS}, got {conditioning!r}"
            )
        resolved_cond = int(cond_dim) if cond_dim is not None else int(hidden_dim)
        if conditioning == "adaln_zero" and resolved_cond == 0:
            raise ValueError("adaln_zero conditioning requires cond_dim > 0")
        if conditioning == "concat" and mlp_ratio is not None:
            raise ValueError("mlp_ratio applies only to adaln_zero conditioning")
        if prediction_type == "flow_map" and out_dim is not None and out_dim != in_dim:
            raise ValueError(
                "prediction_type='flow_map' requires out_dim == in_dim, "
                f"got {out_dim} and {in_dim}"
            )

        super().__init__(
            cond_dim=resolved_cond,
            num_classes=num_classes,
            class_dropout_prob=class_dropout_prob,
            t_embedder=t_embedder,
            y_embedder=y_embedder,
            dt_embedder=dt_embedder,
            guidance_conditioning=guidance_conditioning,
            guidance_embedder=guidance_embedder,
            time_invariant=time_invariant,
            max_time=max_time,
            prediction_type=prediction_type,
        )
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim) if out_dim is not None else self.in_dim
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.conditioning = conditioning

        if conditioning == "adaln_zero":
            act = activation if activation is not None else _tanh_gelu
            self.stem = nn.Linear(self.in_dim, self.hidden_dim)
            self.blocks = nn.ModuleList(
                AdaLNZeroMLPBlock(
                    embed_dim=self.hidden_dim,
                    cond_dim=self.cond_dim,
                    mlp_ratio=mlp_ratio if mlp_ratio is not None else 4.0,
                    act_layer=act,
                )
                for _ in range(self.depth)
            )
            self.head = AdaLNZeroLinearHead(
                embed_dim=self.hidden_dim,
                cond_dim=self.cond_dim,
                out_dim=self.out_dim,
            )
            self._initialize_weights()
        else:
            act = activation if activation is not None else nn.SiLU
            width_in = self.in_dim + self.cond_dim
            layers: list[nn.Module] = []
            for _ in range(self.depth):
                layers.append(nn.Linear(width_in, self.hidden_dim))
                layers.append(act())
                width_in = self.hidden_dim
            layers.append(nn.Linear(self.hidden_dim, self.out_dim))
            self.net = nn.Sequential(*layers)
            self._init_default_embedder_weights()

    def _initialize_weights(self) -> None:
        r"""Reference DiT initialization on the vector stream."""
        _xavier_linear_init(self.stem)
        for module in (self.blocks, self.head):
            module.apply(_xavier_linear_init)
        self._init_default_embedder_weights()
        for block in self.blocks:
            nn.init.zeros_(block.modulation[-1].weight)
            nn.init.zeros_(block.modulation[-1].bias)
        nn.init.zeros_(self.head.modulation[-1].weight)
        nn.init.zeros_(self.head.modulation[-1].bias)
        nn.init.zeros_(self.head.proj.weight)
        nn.init.zeros_(self.head.proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        *,
        s: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        guidance_scale: Optional[torch.Tensor] = None,
        guidance_interval: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""Map ``(B, in_dim)`` to ``(B, out_dim)``.

        Two-time models are called as ``model(x_s, t, s=s)`` and embed
        \(s\) and \(t - s\) in place of \(t\).

        Args:
            x: Input of shape ``(B, in_dim)``; \(x_s\) for the two-time
                prediction types.
            t: Timesteps of shape ``(B,)``; the target time for the two-time
                prediction types. Ignored when the model is unconditional
                (``cond_dim=0``), so library losses that always pass ``t``
                drive a time-invariant field unchanged.
            y: Integer class labels of shape ``(B,)``.
            s: Times of ``x`` of shape ``(B,)`` for the two-time prediction
                types: ``t_embedder`` embeds \(s\) and ``dt_embedder``
                embeds \(t - s\). Rejected by the one-time types.
            cond: Pre-built conditioning vector of shape ``(B, cond_dim)``.
            guidance_scale: Guidance scales \(\omega \geq 1\) of shape
                ``(B,)`` for models with ``guidance_conditioning``;
                \(\omega = 1\) is no guidance.
            guidance_interval: Start and end times of the guidance interval,
                in torchebm time, of shape ``(B, 2)``, for
                ``guidance_conditioning="scale_and_interval"``.

        Returns:
            torch.Tensor: Output of shape ``(B, out_dim)``.
        """
        if self.cond_dim == 0:
            if y is not None or cond is not None or s is not None:
                raise ValueError(
                    f"{type(self).__name__} was built unconditional (cond_dim=0); "
                    "y, s and cond are not accepted"
                )
            return self.net(x)
        c = self._condition(x, t, y, cond, s, guidance_scale, guidance_interval)
        if self.conditioning == "adaln_zero":
            h = self.stem(x)
            for block in self.blocks:
                h = block(h, c)
            return self._output(x, self.head(h, c), s, t)
        return self._output(x, self.net(torch.cat([x, c], dim=-1)), s, t)


def _tanh_gelu() -> nn.Module:
    return nn.GELU(approximate="tanh")
