r"""Stop-gradient loss with a pluggable target."""

from typing import Callable

import torch

from torchebm.core import BaseLoss
from torchebm.losses.functional import stop_gradient_loss


class StopGradientLoss(BaseLoss):
    r"""Stop-gradient loss with a pluggable target.

    Regresses the model output \(x\) onto a target \(f(x, \ldots)\) under
    stop-gradient:

    \[
    L = \big\|x - \mathrm{sg}\big(f(x, \ldots)\big)\big\|^2,
    \]

    with the squared norm summed over the non-batch dimensions. The gradient
    with respect to \(x\) is \(2\,(x - f(x, \ldots))\), so each step moves the
    output toward the target. Drifting (Deng et al., 2026), W-Flow (Han et
    al., 2026) and UOT-GF (Shen et al., 2026) use \(f(x) = x + V(x)\) with a
    velocity \(V\) toward the data; MeanFlow (Geng et al., 2025) uses
    \(f = v + (t - s)\, \tfrac{d}{ds} u_\theta\). A new method can be just a new
    target function \(f(x, \ldots)\).

    ``target`` is called as ``target(input.detach(), *args, **kwargs)`` with
    the extra arguments of `forward` and returns a tensor shaped like
    ``input``. It does not run under `torch.no_grad`, so it may call
    `torch.autograd.grad`, for example to move \(x\) along the gradient of
    an energy; no gradient of the loss flows into it. See
    `stop_gradient_loss`.

    Args:
        target: Function or module that returns the target from the detached
            output and the extra arguments of `forward`.
        **kwargs: Keyword arguments of `BaseLoss`: ``reduction`` (``"mean"``,
            ``"sum"``, or ``"none"``), ``dtype`` and ``device``.

    Example:
        MeanFlow (Geng et al., 2025) with the squared error (\(p = 0\) in
        Eq. 22) written as a target, on a `DiT` with
        ``prediction_type="average_velocity"`` over ImageNet 256 latents; the
        loss equals ``MeanFlowLoss(p=0)``:

        ```python
        from torchebm.interpolants import LinearInterpolant
        from torchebm.losses import StopGradientLoss
        from torchebm.utils import average_velocity_jvp, sample_time_pairs


        def meanflow_target(u, du_ds, velocity, s, t):
            return velocity + (t - s).view(-1, 1, 1, 1) * du_ds


        path = LinearInterpolant()
        loss_fn = StopGradientLoss(meanflow_target)

        s, t = sample_time_pairs(len(x1))
        x_s, v = path(torch.randn_like(x1), x1, s)
        u, du_ds = average_velocity_jvp(model, x_s, s, t, v, y)
        loss = loss_fn(u, du_ds, v, s, t)
        ```

        Drifting (Deng et al., 2026, Algorithms 1 and 2) written as a
        target, one training step of the authors' 2D toy model
        (lambertae.github.io, ``drifting_model_demo.ipynb``): 2048 generated
        samples and 2048 data samples ``positive`` per step, the generated
        samples as negatives with each sample's own pair masked, temperature
        0.05, Adam with learning rate 1e-3 for 2000 steps. The loss is \(D\)
        times the ``mse_loss`` of Algorithm 1, which averages over the
        coordinates:

        ```python
        import torch
        from torch import nn

        from torchebm.losses import StopGradientLoss


        def drifting_target(x, positive, temperature=0.05):
            dist = torch.cdist(x, torch.cat([x, positive]))
            dist[:, : len(x)].fill_diagonal_(1e6)
            logits = -dist / temperature
            kernel = (logits.softmax(-1) * logits.softmax(-2)).sqrt()
            k_neg, k_pos = kernel.split([len(x), len(positive)], dim=1)
            v_pos = k_neg.sum(1, keepdim=True) * (k_pos @ positive)
            v_neg = k_pos.sum(1, keepdim=True) * (k_neg @ x)
            return x + v_pos - v_neg


        model = nn.Sequential(
            nn.Linear(32, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, 2),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = StopGradientLoss(drifting_target)

        x = model(torch.randn(2048, 32))
        loss = loss_fn(x, positive)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ```
    """

    def __init__(self, target: Callable[..., torch.Tensor], **kwargs):
        super().__init__(**kwargs)
        self.target = target

    def forward(self, input: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        r"""Compute the loss of the output against its target.

        Args:
            input: Model output \(x\), shape (batch_size, ...).
            *args: Positional arguments of ``target``.
            **kwargs: Keyword arguments of ``target``.

        Returns:
            Scalar loss, or shape (batch_size,) for ``reduction="none"``.
        """
        target = self.target(input.detach(), *args, **kwargs)
        return stop_gradient_loss(input, target, reduction=self.reduction)


__all__ = ["StopGradientLoss"]
