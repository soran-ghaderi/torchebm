import math

import pytest
import torch
from torch.testing import assert_close

from torchebm.losses import WFlowLoss
from torchebm.losses.functional import w_flow_loss

GROUPS, N_GEN, N_SECOND, N_POS, N_UNCOND, LOCATIONS, DIM = 3, 6, 5, 7, 4, 7, 8
REG, N_ITERS, REG_MARGINAL = 0.05, 10, 3.283


def _reference_barycentric_map(z, support, eps, num_iter):
    r"""Port of ``_sinkhorn_plan_log_impl`` and ``_barycentric_map`` of
    hanjq17/W-Flow (1ccb34ba), ``drift_loss_ot.py``, with the quadratic cost
    and no diagonal mask of every reference configuration."""
    B, N, _ = z.shape
    M = support.shape[1]
    C = torch.cdist(z, support)
    C = 0.5 * C * C
    logK = -C / eps
    log_a = torch.full((B, N), -math.log(N), dtype=z.dtype)
    log_b = torch.full((B, M), -math.log(M), dtype=z.dtype)
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    for _ in range(max(int(num_iter), 1)):
        log_u = log_a - torch.logsumexp(logK + log_v[:, None, :], dim=-1)
        log_v = log_b - torch.logsumexp(logK.transpose(1, 2) + log_u[:, None, :], dim=-1)
    Pi = torch.exp(log_u[:, :, None] + logK + log_v[:, None, :])
    row_mass = Pi.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.bmm(Pi, support) / row_mass


def _reference_drift_loss_ot(gen, fixed_pos, fixed_neg, fixed_uncond=None, weight_uncond=None, num_iter=N_ITERS):
    r"""Port of ``drift_loss_ot`` (``drift_loss_ot.py``) with the settings of
    every reference configuration: ``use_new_cfg``, ``disable_diag_mask``,
    ``use_quadratic_cost``, unit weights and one value of ``R_list``. The
    1e-8 guard of the scale denominator, a no-op for unit weights up to a
    factor \((1 + 10^{-8})^{-1/2}\), is dropped."""
    B, C_g, S = gen.shape
    old_gen = gen.detach()
    with torch.no_grad():
        targets = torch.cat([old_gen, fixed_neg, fixed_pos], dim=1)
        dist = torch.cdist(old_gen, targets)
        scale = (dist * dist).mean().sqrt()
        scale_inputs = torch.clamp(scale / (S**0.5), min=1e-3)
        old_gen_scaled = old_gen / scale_inputs
        pos_scaled = fixed_pos / scale_inputs
        neg_scaled = fixed_neg / scale_inputs
        eps = REG * float(S)
        T_pq = _reference_barycentric_map(old_gen_scaled, pos_scaled, eps, num_iter)
        T_qneg = _reference_barycentric_map(old_gen_scaled, neg_scaled, eps, num_iter)
        V = T_pq - T_qneg
        if fixed_uncond is not None:
            uncond_scaled = fixed_uncond / scale_inputs
            T_quncond = _reference_barycentric_map(old_gen_scaled, uncond_scaled, eps, num_iter)
            V = V + weight_uncond[:, 0].view(-1, 1, 1) * (T_pq - T_quncond)
        f_norm = (V**2).mean()
        goal_scaled = old_gen_scaled + V / torch.sqrt(torch.clamp(f_norm, min=1e-8))
    gen_scaled = gen / scale_inputs
    return torch.mean((gen_scaled - goal_scaled) ** 2, dim=(-1, -2))


def _reference_feature_loss(gen, pos, second, uncond=None, cfg=None, num_iter=N_ITERS):
    r"""Loss of one feature in ``train_step`` (``train.py``) on (groups, n, locations, D) features.

    ``rearrange(f, "b x f d -> (b f) x d")`` is ``f.transpose(1, 2).flatten(0, 1)`` and
    ``repeat(cfg - 1, "b -> (b f)")`` is ``(cfg - 1).repeat_interleave(f)``.
    """
    locations = gen.shape[2]
    gen, pos, second = (f.transpose(1, 2).flatten(0, 1) for f in (gen, pos, second))
    weight_uncond = None
    if uncond is not None:
        uncond = uncond.transpose(1, 2).flatten(0, 1)
        weight_uncond = (cfg - 1).repeat_interleave(locations)[:, None]
    return _reference_drift_loss_ot(gen, pos, second, uncond, weight_uncond, num_iter).mean()


def _reference_source_fixed_sinkhorn(C, eps, tau, num_iter):
    r"""Algorithm 2 of Shen et al. (2026), source-fixed Sinkhorn, on (B, N, M) costs."""
    N, M = C.shape[1:]
    K = -C / eps
    log_b = torch.zeros(C.shape[0], M, dtype=C.dtype)
    for _ in range(num_iter):
        log_a = -math.log(N) - torch.logsumexp(K + log_b[:, None, :], dim=2)
        log_b = -math.log(M) - tau * torch.logsumexp(K + log_a[:, :, None], dim=1)
    log_a = -math.log(N) - torch.logsumexp(K + log_b[:, None, :], dim=2)
    return torch.exp(log_a[:, :, None] + K + log_b[:, None, :])


def _reference_velocity(x, y, eps, tau, num_iter):
    r"""``Velocity(x, y)`` of Shen et al. (2026), App. G.3: the mean of the
    forward (Eq. 119) and reverse (Eq. 120) estimates."""
    N = x.shape[1]
    C = 0.5 * torch.cdist(x, y) ** 2
    P_fwd = _reference_source_fixed_sinkhorn(C, eps, tau, num_iter)
    P_rev = _reference_source_fixed_sinkhorn(C.transpose(1, 2), eps, tau, num_iter)
    v_fwd = torch.bmm(P_fwd, y) / P_fwd.sum(2, keepdim=True) - x
    v_rev = N * (torch.bmm(P_rev.transpose(1, 2), y) - P_rev.sum(1)[:, :, None] * x)
    return 0.5 * (v_fwd + v_rev)


def _reference_uot_gf_loss(gen, pos, second, uncond, cfg, num_iter=N_ITERS):
    r"""Loss of one feature in Algorithm 1 of Shen et al. (2026) on
    (groups, n, locations, D) features, with the feature scaling,
    regularization and field normalization of ``drift_loss_ot`` that
    App. G.5 and G.6 inherit from W-Flow."""
    locations, S = gen.shape[2], gen.shape[-1]
    gen, pos, second, uncond = (f.transpose(1, 2).flatten(0, 1) for f in (gen, pos, second, uncond))
    w = (cfg - 1).repeat_interleave(locations).view(-1, 1, 1)
    tau = REG_MARGINAL / (REG_MARGINAL + REG)
    with torch.no_grad():
        old_gen = gen.detach()
        dist = torch.cdist(old_gen, torch.cat([old_gen, second, pos], dim=1))
        scale = torch.clamp((dist * dist).mean().sqrt() / S**0.5, min=1e-3)
        x, y_pos, y_second, y_uncond = (t / scale for t in (old_gen, pos, second, uncond))
        v_c = _reference_velocity(x, y_pos, REG * S, tau, num_iter)
        v_self = _reference_velocity(x, y_second, REG * S, tau, num_iter)
        v_uncond = _reference_velocity(x, y_uncond, REG * S, tau, num_iter)
        V = (v_c - v_self) + w * (v_c - v_uncond)
        goal = x + V / torch.sqrt(torch.clamp((V**2).mean(), min=1e-8))
    return torch.mean((gen / scale - goal) ** 2)


def _features(locations=LOCATIONS, dtype=torch.float64, device="cpu"):
    torch.manual_seed(0)
    shape = (GROUPS, -1, locations, DIM)
    gen = (torch.randn(GROUPS * N_GEN * locations * DIM, dtype=dtype) * 3).view(shape)
    second = (torch.randn(GROUPS * N_SECOND * locations * DIM, dtype=dtype) * 3).view(shape)
    pos = (torch.randn(GROUPS * N_POS * locations * DIM, dtype=dtype) * 3 + 1).view(shape)
    uncond = (torch.randn(GROUPS * N_UNCOND * locations * DIM, dtype=dtype) * 3 - 1).view(shape)
    cfg = 1 + 3 * torch.rand(GROUPS, dtype=dtype)
    return [t.to(device) for t in (gen, pos, second, uncond, cfg)]


@pytest.mark.parametrize("guidance", [False, True], ids=["no_guidance", "guidance"])
def test_matches_reference(guidance):
    gen, pos, second, uncond, cfg = _features()
    gen.requires_grad_(True)
    if guidance:
        expected = _reference_feature_loss(gen, pos, second, uncond, cfg)
        loss = w_flow_loss(gen, pos, second, uncond, cfg, REG, N_ITERS)
    else:
        expected = _reference_feature_loss(gen, pos, second)
        loss = w_flow_loss(gen, pos, second, reg=REG, n_iters=N_ITERS)
    (expected_grad,) = torch.autograd.grad(expected, gen)
    (grad,) = torch.autograd.grad(loss, gen)
    assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    assert_close(grad, expected_grad, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("n_iters", [1, 3])
def test_matches_reference_for_few_sinkhorn_iterations(n_iters):
    gen, pos, second, uncond, cfg = _features()
    gen.requires_grad_(True)
    expected = _reference_feature_loss(gen, pos, second, uncond, cfg, num_iter=n_iters)
    loss = w_flow_loss(gen, pos, second, uncond, cfg, REG, n_iters)
    (expected_grad,) = torch.autograd.grad(expected, gen)
    (grad,) = torch.autograd.grad(loss, gen)
    assert_close(grad, expected_grad, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("n_iters", [1, N_ITERS])
def test_unbalanced_matches_paper(n_iters):
    gen, pos, second, uncond, cfg = _features()
    gen.requires_grad_(True)
    expected = _reference_uot_gf_loss(gen, pos, second, uncond, cfg, n_iters)
    loss = w_flow_loss(gen, pos, second, uncond, cfg, REG, n_iters, REG_MARGINAL)
    (expected_grad,) = torch.autograd.grad(expected, gen)
    (grad,) = torch.autograd.grad(loss, gen)
    assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    assert_close(grad, expected_grad, rtol=1e-10, atol=1e-14)


def test_unbalanced_tends_to_w_flow_for_large_reg_marginal():
    gen, pos, second, uncond, cfg = _features()
    gen.requires_grad_(True)
    unbalanced = w_flow_loss(gen, pos, second, uncond, cfg, REG, 500, reg_marginal=1e9)
    balanced = w_flow_loss(gen, pos, second, uncond, cfg, REG, 500)
    assert_close(
        torch.autograd.grad(unbalanced, gen)[0], torch.autograd.grad(balanced, gen)[0], rtol=1e-6, atol=1e-9
    )


def test_features_without_locations_match_reference():
    gen, pos, second, uncond, cfg = _features(locations=1)
    expected = _reference_feature_loss(gen, pos, second, uncond, cfg)
    loss = w_flow_loss(gen[:, :, 0], pos[:, :, 0], second[:, :, 0], uncond[:, :, 0], cfg, REG, N_ITERS)
    assert_close(loss, expected, rtol=1e-12, atol=1e-12)


def test_loss_sums_features_and_reduces_per_sample():
    gen, pos, second, uncond, cfg = _features()
    features = [gen, gen[:, :, 0]], [pos, pos[:, :, 0]], [second, second[:, :, 0]], [uncond, uncond[:, :, 0]]
    expected = _reference_feature_loss(gen, pos, second, uncond, cfg) + _reference_feature_loss(
        gen[:, :, :1], pos[:, :, :1], second[:, :, :1], uncond[:, :, :1], cfg
    )
    loss_fn = WFlowLoss(reg=REG, n_iters=N_ITERS)
    assert_close(loss_fn(*features, guidance_scale=cfg), expected, rtol=1e-12, atol=1e-12)
    per_sample = WFlowLoss(reg=REG, n_iters=N_ITERS, reduction="none")(*features, guidance_scale=cfg)
    assert per_sample.shape == (GROUPS, N_GEN)
    assert_close(per_sample.mean(), expected, rtol=1e-12, atol=1e-12)


def test_loss_value_is_one():
    gen, pos, second, uncond, cfg = _features()
    loss = WFlowLoss()(gen, pos, second, uncond, guidance_scale=cfg)
    assert_close(loss, torch.ones_like(loss), rtol=1e-12, atol=1e-12)


def test_guidance_scale_one_is_no_guidance():
    gen, pos, second, uncond, _ = _features()
    gen.requires_grad_(True)
    guided = w_flow_loss(gen, pos, second, uncond, torch.ones(GROUPS, dtype=gen.dtype))
    plain = w_flow_loss(gen, pos, second)
    assert_close(torch.autograd.grad(guided, gen)[0], torch.autograd.grad(plain, gen)[0], rtol=1e-12, atol=0)


def test_no_gradient_flows_into_the_second_batch():
    gen, pos, second, _, _ = _features()
    gen.requires_grad_(True)
    second.requires_grad_(True)
    w_flow_loss(gen, pos, second).backward()
    assert second.grad is None
    assert gen.grad is not None


def test_guidance_scale_and_unconditional_are_given_together():
    gen, pos, second, uncond, cfg = _features()
    with pytest.raises(TypeError, match="together"):
        w_flow_loss(gen, pos, second, uncond)
    with pytest.raises(TypeError, match="together"):
        w_flow_loss(gen, pos, second, guidance_scale=cfg)


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="reg"):
        WFlowLoss(reg=0.0)
    with pytest.raises(ValueError, match="n_iters"):
        WFlowLoss(n_iters=0)
    with pytest.raises(ValueError, match="reg_marginal"):
        WFlowLoss(reg_marginal=0.0)


@pytest.mark.parametrize("reg_marginal", [None, REG_MARGINAL], ids=["balanced", "unbalanced"])
def test_compiles_without_graph_breaks(reg_marginal):
    gen, pos, second, uncond, cfg = _features(dtype=torch.float32)
    loss_fn = WFlowLoss(reg_marginal=reg_marginal)
    compiled = torch.compile(loss_fn, backend="eager", fullgraph=True)
    assert_close(
        compiled(gen, pos, second, uncond, guidance_scale=cfg),
        loss_fn(gen, pos, second, uncond, guidance_scale=cfg),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compile", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("reg_marginal", [None, REG_MARGINAL], ids=["balanced", "unbalanced"])
def test_cuda_bf16_autocast_matches_float64(compile, reg_marginal):
    torch._dynamo.reset()
    gen, pos, second, uncond, cfg = _features(locations=16, dtype=torch.float32, device="cuda")
    gen, pos, second, uncond = (t.bfloat16() for t in (gen, pos, second, uncond))
    gen.requires_grad_(True)
    loss_fn = WFlowLoss(reg=REG, n_iters=N_ITERS, reg_marginal=reg_marginal)
    step = torch.compile(loss_fn, fullgraph=True) if compile else loss_fn
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = step(gen, pos, second, uncond, guidance_scale=cfg)
    (grad,) = torch.autograd.grad(loss, gen)
    gen64 = gen.detach().double().cpu().requires_grad_(True)
    reference = _reference_feature_loss if reg_marginal is None else _reference_uot_gf_loss
    expected = reference(
        gen64, pos.double().cpu(), second.double().cpu(), uncond.double().cpu(), cfg.double().cpu()
    )
    (expected_grad,) = torch.autograd.grad(expected, gen64)
    assert loss.dtype == torch.float32
    assert_close(loss.double().cpu(), expected, rtol=1e-4, atol=0)
    assert_close(grad.double().cpu(), expected_grad, rtol=2e-2, atol=1e-2 * expected_grad.abs().max().item())
