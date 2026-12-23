r"""W-Flow loss for one-step generators."""

from typing import Optional

import torch

from torchebm.core import BaseLoss
from torchebm.losses.drifting import Features
from torchebm.losses.functional import w_flow_loss


class WFlowLoss(BaseLoss):
    r"""W-Flow loss for one-step generators (Han et al., 2026).

    A generator \(x = f_\theta(z, c, \omega)\) is trained along the
    Wasserstein gradient flow of the Sinkhorn divergence to the data: the
    loss regresses the features of each generated sample onto their detached
    values moved by the velocity of the flow (Eq. 14), summed over features
    (Sec. 3.4):

    \[
    L = \sum_j \big\|\phi_j(x) - \mathrm{sg}\big(\phi_j(x)
        + \tilde V_j(\phi_j(x))\big)\big\|^2.
    \]

    The velocity is the barycentric projection of \(x_i\) onto the positives
    \(y_j\) minus its projection onto an independent second batch of
    generated samples \(x'_l\) (Eqs. 12 and 13):

    \[
    V(x_i) = \frac{1}{a_i} \sum_j \pi_{ij}\, y_j
        - \frac{1}{a_i} \sum_l \pi'_{il}\, x'_l,
    \]

    where \(\pi\) and \(\pi'\) are entropic transport plans with the cost
    \(\tfrac{1}{2}\|x - y\|^2\) and regularization \(\varepsilon\) (Eq. 11),
    computed by Sinkhorn iterations, and \(a_i\) is the weight of \(x_i\).
    The positives are data of the sample's class. With guidance, \(V\) adds
    \(\omega - 1\) times the projection onto the positives minus the
    projection onto unconditional data (Eq. 16). Each feature tensor
    holds groups of samples, one field each; see `w_flow_loss`. The features
    come from a pretrained encoder that stays outside the loss; gradients
    flow through it into the generator. Generation is one model call. The
    reference code (hanjq17/W-Flow, ``train.py``) averages over the features
    instead of summing, a constant factor that matters only through gradient
    clipping.

    With ``reg_marginal``, the loss is UOT-GF (Shen et al., 2026): each plan
    keeps its source marginal exact and relaxes its target marginal by a KL
    penalty, and each term of \(V\) uses the average \(\bar P\) of the plan
    from the generated samples to the targets \(y_j\) and the transposed plan
    from the targets to the generated samples (App. G.3):

    \[
    v_y(x_i) = n \sum_j \bar P_{ij}\,(y_j - x_i),
    \qquad V = v_p - v_{q'}.
    \]

    Targets that are over-represented in a batch then receive less mass.

    Args:
        reg: Entropic regularization \(\varepsilon\), relative to the feature
            dimension; the paper uses 0.05, and 0.01 for XL/2.
        n_iters: Number of Sinkhorn iterations \(L\); the paper uses 10, and
            1 for L/2 and XL/2.
        reg_marginal: KL relaxation strength \(\rho\) of the target marginal
            of each plan, relative to the feature dimension like ``reg``;
            ``None`` keeps both marginals exact (W-Flow). UOT-GF uses
            \(\tau = \rho / (\rho + \varepsilon) = 0.985\) with
            \(\varepsilon = 0.05\) and \(L = 10\) for every model (Table 5),
            that is \(\rho \approx 3.283\) (App. G.9).
        **kwargs: Keyword arguments of `BaseLoss`: ``reduction`` (``"mean"``,
            ``"sum"``, or ``"none"``), ``dtype`` and ``device``.

    Example:
        One training step of W-Flow B/2 (Table 5). ``x_pos`` holds 64 data
        latents of each label's class and ``x_uncond`` 32 of random classes;
        the paper's feature encoder is the latent-MAE ResNet of Drifting
        models.

        ```python
        import timm
        import torch
        from diffusers.models import AutoencoderKL

        from torchebm.losses import WFlowLoss, drifting_features
        from torchebm.models import DiT
        from torchebm.utils import sample_guidance

        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").requires_grad_(False)
        encoder = timm.create_model(
            "resnet50", pretrained=True, features_only=True, out_indices=(1, 2, 3, 4)
        ).requires_grad_(False)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        model = DiT(
            input_size=32,
            in_channels=4,
            patch_size=2,
            embed_dim=768,
            depth=12,
            num_heads=12,
            num_classes=1000,
            guidance_conditioning="scale",
            qk_norm=True,
            swiglu=True,
            rope="1d",
            rms_norm=True,
            time_invariant=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.0)
        loss_fn = WFlowLoss(reg=0.05, n_iters=10)


        def features(latents, groups):
            images = (vae.decode(latents / 0.18215).sample + 1) / 2
            maps = encoder((images - mean) / std)
            return [f.unflatten(0, (groups, -1)) for f in [latents.flatten(1)[:, None], *drifting_features(maps)]]


        n_c, n_gen = 128, 64
        y = torch.randint(0, 1000, (n_c,))
        alpha, _ = sample_guidance(n_c, 1.0, 4.0, power=5.0)
        labels, scales = y.repeat_interleave(n_gen), alpha.repeat_interleave(n_gen)
        x = model(torch.randn(n_c * n_gen, 4, 32, 32), y=labels, guidance_scale=scales)
        with torch.no_grad():
            x_second = model(torch.randn(n_c * n_gen, 4, 32, 32), y=labels, guidance_scale=scales)
            positive = features(x_pos, n_c)
            second_batch = features(x_second, n_c)
            unconditional = features(x_uncond, n_c)
        loss = loss_fn(features(x, n_c), positive, second_batch, unconditional, guidance_scale=alpha)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        ```
    """

    def __init__(
        self,
        reg: float = 0.05,
        n_iters: int = 10,
        reg_marginal: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if reg <= 0:
            raise ValueError(f"reg must be positive, got {reg}")
        if n_iters <= 0:
            raise ValueError(f"n_iters must be positive, got {n_iters}")
        if reg_marginal is not None and reg_marginal <= 0:
            raise ValueError(f"reg_marginal must be positive, got {reg_marginal}")
        self.reg = float(reg)
        self.n_iters = int(n_iters)
        self.reg_marginal = None if reg_marginal is None else float(reg_marginal)

    def forward(
        self,
        input: Features,
        positive: Features,
        second_batch: Features,
        unconditional: Optional[Features] = None,
        guidance_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""Sum the W-Flow losses of one feature or a list of features.

        Args:
            input: Features of the generated samples, shape
                (groups, n, ..., D), or a list of such features.
            positive: Features of the positive samples, shape
                (groups, n_pos, ..., D), or a list matching ``input``.
            second_batch: Features of an independent second batch of
                generated samples, shape (groups, n', ..., D), or a list
                matching ``input``.
            unconditional: Features of unconditional data, shape
                (groups, n_uncond, ..., D), or a list matching ``input``.
            guidance_scale: Guidance scale \(\omega\) of each group, shape
                (groups,).

        Returns:
            Scalar loss, or shape (groups, n) for ``reduction="none"``.
        """
        if isinstance(input, torch.Tensor):
            return w_flow_loss(
                input,
                positive,
                second_batch,
                unconditional,
                guidance_scale,
                self.reg,
                self.n_iters,
                self.reg_marginal,
                self.reduction,
            )
        unconditional = [None] * len(input) if unconditional is None else unconditional
        losses = [
            w_flow_loss(
                i, p, s, u, guidance_scale, self.reg, self.n_iters, self.reg_marginal, self.reduction
            )
            for i, p, s, u in zip(input, positive, second_batch, unconditional)
        ]
        return torch.stack(losses).sum(0)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(reg={self.reg}, n_iters={self.n_iters}, "
            f"reg_marginal={self.reg_marginal})"
        )


__all__ = ["WFlowLoss"]
