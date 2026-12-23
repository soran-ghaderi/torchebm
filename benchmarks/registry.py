"""
Auto-discovery benchmark registry for TorchEBM.

Components are discovered from ``torchebm.*`` __init__.py exports by
checking against known base classes.  Per-component overrides (special
init kwargs, dimension caps, custom bench callables, etc.) are declared
in ``COMPONENT_OVERRIDES``.

Adding a new component to torchebm only requires:
  1. Export it in the subpackage __init__.py
  2. (Optional) Add an entry to COMPONENT_OVERRIDES if it has non-default
     construction / benchmark requirements.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import torch
import torch.nn as nn

from torchebm.couplings import resolve_coupling
from torchebm.interpolants import LinearInterpolant


# ---------------------------------------------------------------------------
# Spec dataclass — one per benchmarked component
# ---------------------------------------------------------------------------


@dataclass
class BenchSpec:
    """Describes how to instantiate and benchmark a single component."""

    name: str
    module: str  # category: integrators, interpolants, losses, samplers, models
    cls: Type
    # -- construction helpers --
    model_type: str = "none"  # none | ebm | velocity | ebm_double_well
    init_kwargs: Dict[str, Any] = field(default_factory=dict)
    needs_diffusion: bool = False  # integrators: requires diffusion= kwarg
    needs_momentum: bool = False  # integrators: state includes "p"
    needs_force_velocity: bool = False  # integrators: uses force/velocity (non-separable H)
    needs_metric_fn: bool = False  # samplers: requires a Riemannian metric_fn
    needs_sampler: bool = False  # losses: needs an MCMC sampler
    needs_grad: bool = False  # losses: x.requires_grad_(True)
    returns_tuple: bool = False  # loss forward returns (loss, extras)
    on_outputs: bool = False  # losses: loss_fn on model outputs
    prediction_type: str = "energy"  # losses: output of the benchmark energy model
    call_time_model: bool = False  # samplers: sampler(model, x), no bound model
    max_dim: Optional[int] = None  # cap dim for O(dim²) methods
    max_batch: Optional[int] = None  # cap batch_size
    # -- custom benchmark function --
    bench_fn: Optional[str] = None  # method name to call instead of default
    bench_kwargs: Dict[str, Any] = field(default_factory=dict)
    # -- models with completely custom configs --
    model_configs: Optional[Dict[str, Dict]] = None
    bench_backward: bool = False  # models: include backward pass


# ---------------------------------------------------------------------------
# Per-component overrides (only needed when defaults are insufficient)
# ---------------------------------------------------------------------------


def _meanflow_target(u, du_ds, velocity, s, t):
    return velocity + (t - s).unsqueeze(-1) * du_ds


COMPONENT_OVERRIDES: Dict[str, Dict[str, Any]] = {
    # ── Integrators ──
    "LeapfrogIntegrator": {"needs_momentum": True},
    "GeneralisedLeapfrogIntegrator": {
        "needs_momentum": True,
        "needs_force_velocity": True,
    },
    "EulerMaruyamaIntegrator": {"needs_diffusion": True},
    "HeunIntegrator": {"needs_diffusion": True},
    "RK4Integrator": {},
    "AdaptiveHeunIntegrator": {
        "variants": {
            "adaptive_heun_adaptive": {"bench_kwargs": {"adaptive": True}},
            "adaptive_heun_fixed": {"bench_kwargs": {"adaptive": False}},
        }
    },
    "Bosh3Integrator": {
        "variants": {
            "bosh3_adaptive": {"bench_kwargs": {"adaptive": True}},
            "bosh3_fixed": {"bench_kwargs": {"adaptive": False}},
        }
    },
    "Dopri5Integrator": {
        "variants": {
            "dopri5_adaptive": {"bench_kwargs": {"adaptive": True}},
            "dopri5_fixed": {"bench_kwargs": {"adaptive": False}},
        }
    },
    "Dopri8Integrator": {
        "variants": {
            "dopri8_adaptive": {"bench_kwargs": {"adaptive": True}},
            "dopri8_fixed": {"bench_kwargs": {"adaptive": False}},
        }
    },
    # ── Losses ──
    "ScoreMatching": {
        "model_type": "ebm",
        "needs_grad": True,
        "variants": {
            "score_matching_exact": {
                "init_kwargs": {"hessian_method": "exact"},
                "max_dim": 16,
                "max_batch": 128,
            },
            "score_matching_approx": {"init_kwargs": {"hessian_method": "approx"}},
        },
    },
    "SlicedScoreMatching": {
        "model_type": "ebm",
        "needs_grad": True,
        "init_kwargs": {"n_projections": 5},
    },
    "DenoisingScoreMatching": {
        "model_type": "ebm",
        "needs_grad": True,
    },
    "ContrastiveDivergence": {
        "model_type": "ebm",
        "needs_sampler": True,
        "returns_tuple": True,
        "init_kwargs": {"k_steps": 10, "persistent": False},
    },
    "PersistentContrastiveDivergence": {
        "model_type": "ebm",
        "needs_sampler": True,
        "returns_tuple": True,
        "init_kwargs": {"k_steps": 10},
    },
    # Losses on model outputs: the standard training step with the same
    # work as the legacy entry above (CD-10 negatives, exact score matching
    # capped like score_matching_exact, 5 projections, phase-1 EM).
    "ContrastiveDivergenceLoss": {"model_type": "ebm", "on_outputs": True},
    "ScoreMatchingLoss": {
        "model_type": "ebm",
        "on_outputs": True,
        "max_dim": 16,
        "max_batch": 128,
    },
    "DenoisingScoreMatchingLoss": {
        "model_type": "ebm",
        "prediction_type": "score",
        "on_outputs": True,
    },
    "SlicedScoreMatchingLoss": {
        "model_type": "ebm",
        "prediction_type": "score",
        "on_outputs": True,
        "init_kwargs": {"n_projections": 5},
    },
    "EquilibriumMatchingLoss": {
        "model_type": "velocity",
        "variants": {
            "EquilibriumMatchingLoss": {
                "init_kwargs": {
                    "prediction": "velocity",
                    "energy_type": "none",
                    "interpolant": "linear",
                },
            },
            "equilibrium_matching_loss_fn": {"on_outputs": True},
        },
    },
    "FlowMatchingLoss": {
        "model_type": "velocity",
        "variants": {
            "FlowMatchingLoss": {"init_kwargs": {"interpolant": "linear"}},
            "flow_matching_loss_fn": {"on_outputs": True},
        },
    },
    "ShortcutLoss": {"model_type": "velocity", "on_outputs": True},
    "MeanFlowLoss": {"model_type": "velocity", "on_outputs": True},
    "DriftingLoss": {"model_type": "velocity", "on_outputs": True},
    "WFlowLoss": {
        "model_type": "velocity",
        "on_outputs": True,
        "variants": {
            "WFlowLoss": {},
            "w_flow_unbalanced": {"init_kwargs": {"reg_marginal": 3.283}},
        },
    },
    "StopGradientLoss": {
        "model_type": "velocity",
        "on_outputs": True,
        "init_kwargs": {"target": _meanflow_target},
    },
    "MixedFieldMatchingLoss": {"model_type": "velocity", "on_outputs": True},
    "EnergyMatchingLoss": {
        "model_type": "ebm",
        # lambda_cd=0.0 benchmarks the flow-matching (phase-1) forward without
        # the expensive Langevin negative-sampling chains.
        "init_kwargs": {"lambda_cd": 0.0},
        "variants": {
            "EnergyMatchingLoss": {},
            "energy_matching_loss_fn": {
                "on_outputs": True,
                "prediction_type": "score",
            },
        },
    },
    # ── Samplers ──
    "LangevinDynamics": {
        "model_type": "ebm_double_well",
        "init_kwargs": {"noise_scale": 1.0},
        "variants": {
            "LangevinDynamics": {},
            "langevin_call": {"call_time_model": True},
        },
    },
    "HamiltonianMonteCarlo": {
        "model_type": "ebm_double_well",
        "init_kwargs": {"n_leapfrog_steps": 10},
        "variants": {
            "HamiltonianMonteCarlo": {},
            "hmc_call": {"call_time_model": True},
        },
    },
    "RiemannianManifoldHMC": {
        "model_type": "ebm_double_well",
        "needs_metric_fn": True,
        "init_kwargs": {"n_leapfrog_steps": 5},
    },
    "GradientDescentSampler": {
        "model_type": "ebm_double_well",
        "variants": {
            "GradientDescentSampler": {},
            "gradient_descent_call": {"call_time_model": True},
        },
    },
    "NesterovSampler": {
        "model_type": "ebm_double_well",
        "init_kwargs": {"momentum": 0.9},
        "variants": {
            "NesterovSampler": {},
            "nesterov_call": {"call_time_model": True},
        },
    },
    "FlowSampler": {
        "model_type": "velocity",
        "variants": {
            "flow_sampler_euler": {
                "init_kwargs": {
                    "interpolant": "linear",
                    "prediction": "velocity",
                    "integrator": "euler",
                },
            },
            "flow_sampler_dopri5": {
                "init_kwargs": {
                    "interpolant": "linear",
                    "prediction": "velocity",
                    "integrator": "dopri5",
                },
            },
            "flow_sampler_euler_call": {
                "call_time_model": True,
                "init_kwargs": {"interpolant": "linear", "integrator": "euler"},
            },
            "flow_sampler_dopri5_call": {
                "call_time_model": True,
                "init_kwargs": {"interpolant": "linear", "integrator": "dopri5"},
            },
        },
    },
    "FlowMapSampler": {
        "model_type": "velocity",
        "variants": {
            "flow_map_sampler_call": {"call_time_model": True},
        },
    },
    "MixedFieldSampler": {
        "model_type": "velocity",
        "variants": {
            "mixed_field_sampler_call": {"call_time_model": True},
        },
    },
    # ── Interpolants (defaults are fine — no overrides needed) ──
    "VariancePreservingInterpolant": {
        "init_kwargs": {"sigma_min": 0.1, "sigma_max": 20.0},
    },
    # ── Models (completely custom configs) ──
    "DiT": {
        "model_configs": {
            "small": {
                "input_size": 16,
                "patch_size": 4,
                "embed_dim": 128,
                "depth": 4,
                "num_heads": 4,
                "bs": 16,
            },
            "medium": {
                "input_size": 32,
                "patch_size": 4,
                "embed_dim": 256,
                "depth": 8,
                "num_heads": 8,
                "bs": 8,
            },
            "large": {
                "input_size": 32,
                "patch_size": 4,
                "embed_dim": 512,
                "depth": 12,
                "num_heads": 8,
                "bs": 4,
            },
        },
        "variants": {
            "transformer_fwd": {},
            "transformer_fwd_bwd": {"bench_backward": True},
            "lightningdit_fwd_bwd": {
                "bench_backward": True,
                "init_kwargs": {"swiglu": True, "rope": "2d", "rms_norm": True},
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Category → (package path, base class import path)
# ---------------------------------------------------------------------------

_CATEGORY_MAP = {
    "integrators": (
        "torchebm.integrators",
        "torchebm.core.base_integrator.BaseIntegrator",
    ),
    "interpolants": (
        "torchebm.interpolants",
        "torchebm.core.base_interpolant.BaseInterpolant",
    ),
    "losses": ("torchebm.losses", "torchebm.core.base_loss.BaseLoss"),
    "samplers": ("torchebm.samplers", "torchebm.core.base_sampler.BaseSampler"),
    "models": ("torchebm.models", None),  # no single base; use __all__ directly
}

# Names to exclude from auto-discovery (utilities, enums, functions, etc.)
_SKIP_NAMES = {
    "PredictionType",
    "mean_flat",
    "get_interpolant",
    "compute_eqm_ct",
    "dispersive_loss",
    "_integrate_time_grid",
    "expand_t_like_x",
    "LabelClassifierFreeGuidance",
    "AdaLNZeroBlock",
    "AdaLNZeroPatchHead",
    "ConvPatchEmbed2d",
    "FeedForward",
    "LabelEmbedder",
    "MLPTimestepEmbedder",
    "MultiheadSelfAttention",
    "build_2d_sincos_pos_embed",
    "patchify2d",
    "unpatchify2d",
}


def _resolve_class(dotted: str):
    mod_path, cls_name = dotted.rsplit(".", 1)
    return getattr(importlib.import_module(mod_path), cls_name)


def _is_benchmarkable(obj, base_cls) -> bool:
    return isinstance(obj, type) and issubclass(obj, base_cls) and obj is not base_cls


# ---------------------------------------------------------------------------
# Auto-discovery
# ---------------------------------------------------------------------------


def discover_components() -> List[BenchSpec]:
    """Scan torchebm subpackages and return BenchSpec for every exported component."""
    specs: List[BenchSpec] = []

    for category, (pkg_path, base_cls_path) in _CATEGORY_MAP.items():
        pkg = importlib.import_module(pkg_path)
        base_cls = _resolve_class(base_cls_path) if base_cls_path else None
        export_names = getattr(pkg, "__all__", [])

        for name in export_names:
            if name in _SKIP_NAMES:
                continue
            obj = getattr(pkg, name, None)
            if obj is None or not isinstance(obj, type):
                continue
            if base_cls and not _is_benchmarkable(obj, base_cls):
                continue

            overrides = COMPONENT_OVERRIDES.get(name, {})
            if overrides.get("skip"):
                continue

            # Handle "variants" (e.g. ScoreMatching with exact/approx, Transformer fwd/fwd_bwd)
            variants = (
                overrides.pop("variants", None) if "variants" in overrides else None
            )
            if variants:
                for variant_name, variant_overrides in variants.items():
                    merged = {**overrides, **variant_overrides}
                    merged_init = {
                        **overrides.get("init_kwargs", {}),
                        **variant_overrides.get("init_kwargs", {}),
                    }
                    specs.append(
                        _build_spec(
                            variant_name,
                            category,
                            obj,
                            {**merged, "init_kwargs": merged_init},
                        )
                    )
            else:
                specs.append(_build_spec(name, category, obj, overrides))

    return specs


def _build_spec(name: str, module: str, cls: Type, overrides: Dict) -> BenchSpec:
    return BenchSpec(
        name=name,
        module=module,
        cls=cls,
        model_type=overrides.get("model_type", "none"),
        init_kwargs=overrides.get("init_kwargs", {}),
        needs_diffusion=overrides.get("needs_diffusion", False),
        needs_momentum=overrides.get("needs_momentum", False),
        needs_force_velocity=overrides.get("needs_force_velocity", False),
        needs_metric_fn=overrides.get("needs_metric_fn", False),
        needs_sampler=overrides.get("needs_sampler", False),
        needs_grad=overrides.get("needs_grad", False),
        returns_tuple=overrides.get("returns_tuple", False),
        on_outputs=overrides.get("on_outputs", False),
        prediction_type=overrides.get("prediction_type", "energy"),
        call_time_model=overrides.get("call_time_model", False),
        max_dim=overrides.get("max_dim"),
        max_batch=overrides.get("max_batch"),
        bench_fn=overrides.get("bench_fn"),
        bench_kwargs=overrides.get("bench_kwargs", {}),
        model_configs=overrides.get("model_configs"),
        bench_backward=overrides.get("bench_backward", False),
    )


# ---------------------------------------------------------------------------
# Template factories — build (callable, extra_info) for each category
# ---------------------------------------------------------------------------


def _ess_from_chain(chain):
    """Compute effective sample size from a 1D chain via FFT autocorrelation."""
    n = len(chain)
    if n < 2:
        return float(n)
    x = chain - chain.mean()
    fft_x = torch.fft.rfft(x, n=2 * n)
    acf = torch.fft.irfft(fft_x * fft_x.conj(), n=2 * n)[:n]
    if acf[0].item() == 0:
        return float(n)
    acf = acf / acf[0]
    total = 0.0
    for i in range(1, n):
        if acf[i].item() < 0:
            break
        total += acf[i].item()
    tau = 1.0 + 2.0 * total
    return n / max(tau, 1.0)


_STEP_SIZE = 1e-3
_DIFFUSION_COEFF = 0.1
_BARRIER_HEIGHT = 2.0
_CD_STEP_SIZE = 1e-2
_CD_K_STEPS = 10
_DSM_NOISE_SCALE = 1e-2
_EM_SIGMA = 0.1
_MLP_HIDDEN = 128


class _MLPEnergy(nn.Module):
    def __init__(self, dim, hidden=_MLP_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class _MLPVelocity(nn.Module):
    def __init__(self, dim, hidden=_MLP_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )
        self._dim = dim

    def forward(self, x, t=None, **kwargs):
        if t is None:
            t = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        if t.dim() == 0:
            t = t.expand(x.shape[0])
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        xt = torch.cat([x.view(x.shape[0], -1), t], dim=-1)
        return self.net(xt).view_as(x)


def _wrap_ebm(net, device, dtype, prediction_type="energy"):
    from torchebm.core.base_model import BaseModel

    class _W(BaseModel):
        def __init__(self, n, d, dt):
            super().__init__(dtype=dt, prediction_type=prediction_type)
            self.net = n
            self._device = d
            self.to(d)

        def forward(self, x):
            return self.net(x)

    return _W(net, device, dtype)


class _CountingDrift:
    """Wrap a drift callable to count total invocations."""

    __slots__ = ("_fn", "count")

    def __init__(self, fn):
        self._fn = fn
        self.count = 0

    def __call__(self, x, t):
        self.count += 1
        return self._fn(x, t)


_STAGES_PER_STEP = {
    "LeapfrogIntegrator": 2,
    "EulerMaruyamaIntegrator": 1,
    "HeunIntegrator": 2,
    "RK4Integrator": 4,
    "AdaptiveHeunIntegrator": 2,
    "Bosh3Integrator": 3,
    "Dopri5Integrator": 6,
    "Dopri8Integrator": 13,
}


def _make_drift(net, device, dtype):
    def drift(x, t):
        x_req = x.detach().requires_grad_(True)
        e = net(x_req)
        return -torch.autograd.grad(e.sum(), x_req)[0]

    return drift


def _make_data(bs, dim, device, dtype):
    return torch.randn(bs, dim, device=device, dtype=dtype)


# ── Category templates ──


def build_integrator_bench(
    spec: BenchSpec,
    dim: int,
    bs: int,
    n_steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Callable, Dict]:
    net = _MLPEnergy(dim).to(device, dtype)
    integrator = spec.cls(device=device, dtype=dtype)
    raw_drift = _make_drift(net, device, dtype)
    x0 = _make_data(bs, dim, device, dtype)
    step_size = torch.tensor(_STEP_SIZE, device=device, dtype=dtype)

    _adaptive = spec.bench_kwargs.get("adaptive", False)
    cls_name = spec.cls.__name__

    # Use counting drift for adaptive integrators
    if _adaptive:
        counting_drift = _CountingDrift(raw_drift)
        drift = counting_drift
    else:
        counting_drift = None
        drift = raw_drift

    if spec.needs_force_velocity:
        # Non-separable Hamiltonian integrator (e.g. GeneralisedLeapfrog).
        # We benchmark its machinery on the trivial separable case:
        # force(x, p, t) = drift(x, t) (≡ -∂U/∂x), velocity(x, p, t) = p.
        p0 = torch.randn_like(x0)

        def _force(x_, p_, t_):
            return drift(x_, t_)

        def _velocity(x_, p_, t_):
            return p_

        def fn():
            integrator.integrate(
                state={"x": x0.clone(), "p": p0.clone()},
                step_size=step_size,
                n_steps=n_steps,
                force=_force,
                velocity=_velocity,
            )

    elif spec.needs_momentum:
        p0 = torch.randn_like(x0)

        def fn():
            integrator.integrate(
                state={"x": x0.clone(), "p": p0.clone()},
                step_size=step_size,
                n_steps=n_steps,
                drift=drift,
            )

    elif spec.needs_diffusion:
        diffusion_val = torch.tensor(_DIFFUSION_COEFF, device=device, dtype=dtype)

        def fn():
            integrator.integrate(
                state={"x": x0.clone()},
                step_size=step_size,
                n_steps=n_steps,
                drift=drift,
                diffusion=lambda x, t: diffusion_val,
            )

    else:

        def fn():
            integrator.integrate(
                state={"x": x0.clone()},
                step_size=step_size,
                n_steps=n_steps,
                drift=drift,
                adaptive=_adaptive,
            )

    info = {"module": spec.module, "batch_size": bs, "dim": dim, "n_steps": n_steps}
    if "adaptive" in spec.bench_kwargs:
        info["adaptive"] = spec.bench_kwargs["adaptive"]

    # Drift evaluation metrics
    if counting_drift is not None:
        info["_counting_drift"] = counting_drift
    elif cls_name in _STAGES_PER_STEP:
        info["drift_evals_per_step"] = _STAGES_PER_STEP[cls_name]

    return fn, info


def build_interpolant_bench(
    spec: BenchSpec,
    dim: int,
    bs: int,
    n_steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Callable, Dict]:
    interp = spec.cls(**spec.init_kwargs)
    x0 = _make_data(bs, dim, device, dtype)
    x1 = _make_data(bs, dim, device, dtype)
    t = torch.rand(bs, device=device, dtype=dtype)

    def fn():
        interp.interpolate(x0, x1, t)

    info = {"module": spec.module, "batch_size": bs, "dim": dim}
    return fn, info


def _path_sample(path, x, device, dtype, coupling=None):
    x0 = torch.randn_like(x)
    if coupling is not None:
        x0, x = coupling(x0, x)
    t = torch.rand(x.shape[0], device=device, dtype=dtype)
    x_t, u_t = path(x0, x, t)
    return x_t, u_t, t


def _step_contrastive_divergence(loss_fn, model, x, device, dtype):
    from torchebm.samplers.langevin_dynamics import LangevinDynamics

    sampler = LangevinDynamics(
        model=model, step_size=_CD_STEP_SIZE, device=device, dtype=dtype
    )

    def step():
        x_neg = sampler.sample(x=x, n_steps=_CD_K_STEPS)
        return loss_fn(model(x), model(x_neg))

    return step


def _step_score_matching(loss_fn, model, x, device, dtype):
    from torch.func import grad, jacrev, vmap

    score_fn = grad(lambda x_i: -model(x_i.unsqueeze(0)).squeeze())

    def divergence_fn(x_i):
        return jacrev(score_fn)(x_i).diagonal().sum()

    def step():
        x_in = x.detach().requires_grad_(True)
        return loss_fn(vmap(score_fn)(x_in), vmap(divergence_fn)(x_in))

    return step


def _step_denoising_score_matching(loss_fn, model, x, device, dtype):
    def step():
        noise = torch.randn_like(x) * _DSM_NOISE_SCALE
        return loss_fn(model(x + noise), -noise / _DSM_NOISE_SCALE**2)

    return step


def _step_sliced_score_matching(loss_fn, model, x, device, dtype):
    x_tiled = x.repeat(loss_fn.n_projections, 1)

    def step():
        x_in = x_tiled.detach().requires_grad_(True)
        return loss_fn(model(x_in), x_in)

    return step


def _step_flow_matching(loss_fn, model, x, device, dtype):
    path = LinearInterpolant()

    def step():
        x_t, u_t, t = _path_sample(path, x, device, dtype)
        return loss_fn(model(x_t, t), u_t)

    return step


def _step_equilibrium_matching(loss_fn, model, x, device, dtype):
    path = LinearInterpolant()

    def step():
        x_t, u_t, t = _path_sample(path, x, device, dtype)
        return loss_fn(model(x_t, torch.zeros_like(t)), u_t, t)

    return step


def _step_mixed_field_matching(loss_fn, model, x, device, dtype):
    path = LinearInterpolant()

    def step():
        t = loss_fn.sample_times(x.shape[0], device=device, dtype=dtype)
        x_t, u_t = path(torch.randn_like(x), x, t)
        return loss_fn(model(x_t, t.clamp(max=0.8)), u_t, t)

    return step


def _step_shortcut(loss_fn, model, x, device, dtype):
    path = LinearInterpolant()

    def step():
        x_t, _, t = _path_sample(path, x, device, dtype)
        d = 0.5 * (1 - t)
        with torch.no_grad():
            u1 = model(x_t, t + d)
            u2 = model(x_t + d.unsqueeze(-1) * u1, t + 2 * d)
        return loss_fn(model(x_t, t + 2 * d), u1, u2)

    return step


def _step_meanflow(loss_fn, model, x, device, dtype):
    path = LinearInterpolant()

    def step():
        x_s, v, s = _path_sample(path, x, device, dtype)
        u, du_ds = torch.func.jvp(model, (x_s, s), (v, torch.ones_like(s)))
        return loss_fn(u, du_ds, v, s, torch.ones_like(s))

    return step


def _step_drifting(loss_fn, model, x, device, dtype):
    positive = x.unflatten(0, (8, -1))

    def step():
        return loss_fn(model(torch.randn_like(x)).unflatten(0, (8, -1)), positive)

    return step


def _step_w_flow(loss_fn, model, x, device, dtype):
    positive = x.unflatten(0, (8, -1))

    def step():
        with torch.no_grad():
            second_batch = model(torch.randn_like(x)).unflatten(0, (8, -1))
        return loss_fn(model(torch.randn_like(x)).unflatten(0, (8, -1)), positive, second_batch)

    return step


def _step_energy_matching(loss_fn, model, x, device, dtype):
    path = LinearInterpolant()
    coupling = resolve_coupling("ot", default="ot", owner="benchmark")

    def step():
        x_t, u_t, t = _path_sample(path, x, device, dtype, coupling)
        x_t = x_t + _EM_SIGMA * torch.randn_like(x_t)
        return loss_fn(model(x_t), u_t, t)

    return step


_LOSS_FN_STEPS = {
    "ContrastiveDivergenceLoss": _step_contrastive_divergence,
    "ScoreMatchingLoss": _step_score_matching,
    "DenoisingScoreMatchingLoss": _step_denoising_score_matching,
    "SlicedScoreMatchingLoss": _step_sliced_score_matching,
    "FlowMatchingLoss": _step_flow_matching,
    "EquilibriumMatchingLoss": _step_equilibrium_matching,
    "MixedFieldMatchingLoss": _step_mixed_field_matching,
    "EnergyMatchingLoss": _step_energy_matching,
    "ShortcutLoss": _step_shortcut,
    "MeanFlowLoss": _step_meanflow,
    "DriftingLoss": _step_drifting,
    "WFlowLoss": _step_w_flow,
    "StopGradientLoss": _step_meanflow,
}


def _loss_info(spec, eff_bs, eff_dim, net):
    return {
        "module": spec.module,
        "batch_size": eff_bs,
        "dim": eff_dim,
        "n_params": sum(p.numel() for p in net.parameters()),
        "includes_backward": True,
    }


def build_loss_bench(
    spec: BenchSpec,
    dim: int,
    bs: int,
    n_steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Callable, Dict]:
    eff_dim = min(dim, spec.max_dim) if spec.max_dim else dim
    eff_bs = min(bs, spec.max_batch) if spec.max_batch else bs

    # Build model
    if spec.model_type == "ebm":
        net = _MLPEnergy(eff_dim).to(device, dtype)
        model = _wrap_ebm(net, device, dtype, spec.prediction_type)
    elif spec.model_type == "velocity":
        net = _MLPVelocity(eff_dim).to(device, dtype)
        model = net
    else:
        raise ValueError(f"Unknown model_type {spec.model_type!r} for loss {spec.name}")

    if spec.on_outputs:
        loss_fn = spec.cls(device=device, dtype=dtype, **spec.init_kwargs)
        x = _make_data(eff_bs, eff_dim, device, dtype)
        step = _LOSS_FN_STEPS[spec.cls.__name__](loss_fn, model, x, device, dtype)

        def fn():
            step().backward()
            net.zero_grad()

        def _quality_fn():
            loss_val = step().detach()
            return {
                "loss_value": round(loss_val.item(), 6),
                "loss_is_finite": bool(torch.isfinite(loss_val).item()),
            }

        info = _loss_info(spec, eff_bs, eff_dim, net)
        info["_quality_fn"] = _quality_fn
        return fn, info

    # Build loss
    init_kw: Dict[str, Any] = {"device": device, "dtype": dtype, **spec.init_kwargs}

    if spec.needs_sampler:
        from torchebm.samplers.langevin_dynamics import LangevinDynamics

        sampler = LangevinDynamics(
            model=model, step_size=_CD_STEP_SIZE, device=device, dtype=dtype
        )
        init_kw["sampler"] = sampler

    if spec.model_type in ("ebm", "velocity"):
        init_kw["model"] = model

    loss_fn = spec.cls(**init_kw)
    x = _make_data(eff_bs, eff_dim, device, dtype)
    if spec.needs_grad:
        x = x.requires_grad_(True)

    if spec.returns_tuple:

        def fn():
            loss, _ = loss_fn(x)
            loss.backward()
            net.zero_grad()

    else:

        def fn():
            loss = loss_fn(x)
            loss.backward()
            net.zero_grad()

    info = _loss_info(spec, eff_bs, eff_dim, net)

    # Loss sanity check (run once, not timed)
    _loss_fn_q = loss_fn
    _x_q = _make_data(eff_bs, eff_dim, device, dtype)
    if spec.needs_grad:
        _x_q = _x_q.requires_grad_(True)
    _returns_tuple = spec.returns_tuple

    def _quality_fn():
        metrics = {}
        try:
            result = _loss_fn_q(_x_q)
            loss_val = result[0] if _returns_tuple else result
            val = loss_val.detach().item()
            metrics["loss_value"] = round(val, 6)
            metrics["loss_is_finite"] = bool(torch.isfinite(loss_val).item())
        except Exception:
            metrics["loss_is_finite"] = False
        return metrics

    info["_quality_fn"] = _quality_fn
    return fn, info


def build_sampler_bench(
    spec: BenchSpec,
    dim: int,
    bs: int,
    n_steps: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Callable, Dict]:
    init_kw: Dict[str, Any] = {"device": device, "dtype": dtype, **spec.init_kwargs}

    if spec.model_type == "ebm_double_well":
        from torchebm.core.base_model import DoubleWellModel

        model = DoubleWellModel(
            barrier_height=_BARRIER_HEIGHT,
            dtype=dtype,
            prediction_type=(
                "score"
                if spec.call_time_model and spec.cls.prediction_type == "score"
                else "energy"
            ),
        ).to(device)
        init_kw["model"] = model
        init_kw.setdefault("step_size", _STEP_SIZE)
    elif spec.model_type == "velocity":
        vel_model = _MLPVelocity(dim).to(device, dtype)
        init_kw["model"] = vel_model
    else:
        raise ValueError(
            f"Unknown model_type {spec.model_type!r} for sampler {spec.name}"
        )

    if spec.needs_metric_fn:
        from torchebm.integrators import GeneralisedLeapfrogIntegrator

        # Identity metric — reduces RMHMC to plain HMC but exercises the
        # full Riemannian code path (Cholesky, solves, GLI Picard loops).
        _dim = dim

        def _metric_fn(x):
            eye = torch.eye(_dim, dtype=x.dtype, device=x.device)
            return eye.expand(x.shape[0], _dim, _dim).contiguous()

        init_kw["metric_fn"] = _metric_fn
        init_kw["integrator"] = GeneralisedLeapfrogIntegrator(
            device=device, dtype=dtype, solver_max_iter=4
        )

    x0 = _make_data(bs, dim, device, dtype)

    if spec.call_time_model:
        model = init_kw.pop("model")
        sampler = spec.cls(**init_kw)

        def fn():
            sampler(model, x0, n_steps=n_steps)

    else:
        sampler = spec.cls(**init_kw)

    if spec.call_time_model:
        pass
    elif spec.bench_fn:
        method = getattr(sampler, spec.bench_fn)
        call_kwargs = {"num_steps": n_steps, **spec.bench_kwargs}

        def fn():
            method(x0, **call_kwargs)

    else:

        def fn():
            sampler.sample(x=x0, n_steps=n_steps, n_samples=bs, dim=dim)

    info = {"module": spec.module, "batch_size": bs, "dim": dim, "n_steps": n_steps}

    # Gradient evaluation counts
    cls_name = spec.cls.__name__
    if cls_name == "LangevinDynamics":
        info["gradient_evals"] = n_steps
    elif cls_name == "HamiltonianMonteCarlo":
        n_lf = spec.init_kwargs.get("n_leapfrog_steps", 10)
        info["gradient_evals"] = n_steps * (n_lf + 1)
    elif cls_name in ("GradientDescentSampler", "NesterovSampler"):
        info["gradient_evals"] = n_steps

    # Quality metrics for MCMC samplers (not timed)
    if (
        spec.cls.__name__ in ("HamiltonianMonteCarlo", "LangevinDynamics")
        and not spec.bench_fn
        and not spec.call_time_model
    ):
        _sampler_q = sampler
        _x0_q = x0
        _n_steps_q = min(n_steps, 100)
        _bs_q = bs
        _dim_q = dim
        _cls_name = spec.cls.__name__

        def _quality_fn():
            metrics = {}
            try:
                result = _sampler_q.sample(
                    x=_x0_q.clone(),
                    n_steps=_n_steps_q,
                    n_samples=_bs_q,
                    dim=_dim_q,
                    return_diagnostics=True,
                )
                if isinstance(result, tuple) and len(result) == 2:
                    samples, diagnostics = result
                    if diagnostics is not None and diagnostics.dim() >= 2:
                        # HMC acceptance rate
                        if (
                            _cls_name == "HamiltonianMonteCarlo"
                            and diagnostics.shape[1] >= 4
                        ):
                            acc = diagnostics[:, 3, 0, 0].mean().item()
                            metrics["acceptance_rate"] = round(acc, 4)
                        # ESS from energy chain
                        if diagnostics.shape[1] >= 3:
                            energy_chain = (
                                diagnostics[:, 2, 0, 0].detach().cpu().float()
                            )
                            ess = _ess_from_chain(energy_chain)
                            metrics["ess"] = round(ess, 2)
            except Exception:
                pass
            return metrics

        info["_quality_fn"] = _quality_fn

    return fn, info


def build_model_bench(
    spec: BenchSpec,
    dim: int,
    bs: int,
    n_steps: int,
    device: torch.device,
    dtype: torch.dtype,
    scale: str = "small",
) -> Tuple[Callable, Dict]:
    if spec.model_configs is None:
        raise ValueError(f"Model {spec.name} requires model_configs in overrides")

    cfg = spec.model_configs[scale]
    bs_model = cfg.pop("bs", bs)
    model = spec.cls(in_channels=3, out_channels=3, **cfg, **spec.init_kwargs).to(device, dtype)

    input_size = cfg["input_size"]
    embed_dim = cfg["embed_dim"]
    x = torch.randn(bs_model, 3, input_size, input_size, device=device, dtype=dtype)
    cond = torch.randn(bs_model, embed_dim, device=device, dtype=dtype)

    if spec.bench_backward:
        target = torch.randn_like(x)

        def fn():
            out = model(x, cond=cond)
            loss = (out - target).pow(2).mean()
            loss.backward()
            model.zero_grad()

    else:

        def fn():
            model(x, cond=cond)

    info = {
        "module": spec.module,
        "batch_size": bs_model,
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    }
    return fn, info


# ── Dispatch table ──

TEMPLATE_BUILDERS = {
    "integrators": build_integrator_bench,
    "interpolants": build_interpolant_bench,
    "losses": build_loss_bench,
    "samplers": build_sampler_bench,
    "models": build_model_bench,
}


# ---------------------------------------------------------------------------
# Mode transformation (eager | compiled | amp_fp16) — shared by benchmarks
# and profiler so both paths time identical callables.
# ---------------------------------------------------------------------------


def apply_mode(fn: Callable, mode: str, device: torch.device) -> Callable:
    """Wrap a zero-arg callable according to the requested execution mode."""
    if mode == "compiled":
        return torch.compile(fn, mode="default")
    if mode == "amp_fp16":
        _orig = fn
        _dev_type = device.type

        def _amp():
            with torch.autocast(device_type=_dev_type, dtype=torch.float16):
                _orig()

        return _amp
    return fn
