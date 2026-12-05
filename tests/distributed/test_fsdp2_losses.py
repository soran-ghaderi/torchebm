r"""Loss-family audit under FSDP2 (shard-inside pattern).

First-order objectives run through FSDP2 hooks unchanged and must match an
unsharded per-rank replica: contrastive divergence (k no-grad sampler
forwards, two grad-tracked forwards, one backward), implicit EqM, mixed-field
matching, and the drifting, W-Flow and stop-gradient losses on a sharded
generator. Their parameter gradients follow the data-parallel convention: the
sharded gradient equals the cross-rank mean of the per-rank reference
gradients.

Objectives that backpropagate through an input-gradient built with
`create_graph=True` (the Energy Matching flow term, explicit EqM energies)
cannot run under FSDP2 hooks (post-backward resharding frees storage the
second-order backward references) and must fail fast with an actionable
error in training mode; their eval-mode paths are first-order and must still
match the reference.
"""

import copy
import sys

import pytest
import torch
import torch.distributed as dist
from torch import nn

from torchebm.core import BaseModel
from torchebm.losses import (
    ContrastiveDivergence,
    DriftingLoss,
    EnergyMatchingLoss,
    EquilibriumMatchingLoss,
    MixedFieldMatchingLoss,
    StopGradientLoss,
    WFlowLoss,
)
from torchebm.samplers import LangevinDynamics

from dist_harness import dist_device, dist_mesh, make_generator, save_result, spawn_dist

fsdp = pytest.importorskip("torch.distributed.fsdp")

pytestmark = [
    pytest.mark.distributed,
    pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable"),
    pytest.mark.skipif(
        sys.platform == "win32", reason="gloo spawn harness is POSIX-only"
    ),
    pytest.mark.skipif(not hasattr(fsdp, "fully_shard"), reason="FSDP2 unavailable"),
]

DIM = 4
BATCH = 8


class MLPEnergy(BaseModel):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DIM, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FieldNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DIM + 1, 16), nn.SiLU(), nn.Linear(16, DIM)
        )

    def forward(self, x, t):
        return self.net(torch.cat([x, t.reshape(-1, 1)], dim=-1))


def _shard_net(model, world_size):
    mesh = dist_mesh(world_size)
    for m in model.net:
        if isinstance(m, nn.Linear):
            fsdp.fully_shard(m, mesh=mesh)
    fsdp.fully_shard(model.net, mesh=mesh)
    return model


def _pair(cls, world_size):
    torch.manual_seed(0)
    model = cls().to(dist_device())
    ref = copy.deepcopy(model)
    return _shard_net(model, world_size), ref


def _local_batch(rank):
    torch.manual_seed(100 + rank)
    return torch.randn(BATCH, DIM).to(dist_device())


def _grad_err(model, ref, world_size):
    r"""Max |sharded grad - cross-rank mean of reference grads| over params."""
    from torch.distributed.tensor import DTensor

    ref_params = dict(ref.named_parameters())
    err = 0.0
    for name, p in model.named_parameters():
        rg = ref_params[name].grad.detach().clone()
        dist.all_reduce(rg)
        rg /= world_size
        sg = p.grad
        if isinstance(sg, DTensor):
            sg = sg.full_tensor()
        err = max(err, (sg - rg).abs().max().item())
    return err


def _cd_loss(model):
    return ContrastiveDivergence(
        model=model,
        sampler=LangevinDynamics(model=model, step_size=0.01),
        k_steps=3,
        persistent=False,
        device=dist_device(),
    )


def _cd_worker(rank, world_size, tmpdir):
    model, ref = _pair(MLPEnergy, world_size)
    x = _local_batch(rank)
    loss, _ = _cd_loss(model)(x, generator=make_generator(9))
    loss.backward()
    ref_loss, _ = _cd_loss(ref)(x, generator=make_generator(9))
    ref_loss.backward()
    save_result(
        tmpdir,
        rank,
        {
            "loss_err": abs(loss.item() - ref_loss.item()),
            "grad_err": _grad_err(model, ref, world_size),
        },
    )


def test_contrastive_divergence_matches_unsharded_reference():
    for res in spawn_dist(_cd_worker):
        assert res["loss_err"] < 1e-6, res
        assert res["grad_err"] < 1e-5, res


def _eqm_worker(rank, world_size, tmpdir):
    model, ref = _pair(FieldNet, world_size)
    x = _local_batch(rank)
    loss = EquilibriumMatchingLoss(model=model)(
        x, generator=make_generator(9)
    )
    loss.backward()
    ref_loss = EquilibriumMatchingLoss(model=ref)(
        x, generator=make_generator(9)
    )
    ref_loss.backward()
    save_result(
        tmpdir,
        rank,
        {
            "loss_err": abs(loss.item() - ref_loss.item()),
            "grad_err": _grad_err(model, ref, world_size),
        },
    )


def test_implicit_eqm_matches_unsharded_reference():
    for res in spawn_dist(_eqm_worker):
        assert res["loss_err"] < 1e-6, res
        assert res["grad_err"] < 1e-5, res


def _em_worker(rank, world_size, tmpdir):
    model, ref = _pair(MLPEnergy, world_size)
    x = _local_batch(rank)
    out = {}

    em = EnergyMatchingLoss(model=model, lambda_cd=0.0, n_langevin_steps=2)
    try:
        em(x, generator=make_generator(5))
        out["train_error"] = ""
    except RuntimeError as e:
        out["train_error"] = str(e)

    model.eval()
    ref.eval()
    em_ref = EnergyMatchingLoss(model=ref, lambda_cd=0.0, n_langevin_steps=2)
    val = em(x, generator=make_generator(5))
    ref_val = em_ref(x, generator=make_generator(5))
    out["eval_err"] = abs(val.item() - ref_val.item())
    save_result(tmpdir, rank, out)


def test_energy_matching_fails_fast_in_training_and_matches_in_eval():
    for res in spawn_dist(_em_worker):
        assert "DTensor" in res["train_error"], res
        assert res["eval_err"] < 1e-6, res


def _eqm_explicit_worker(rank, world_size, tmpdir):
    model, ref = _pair(FieldNet, world_size)
    x = _local_batch(rank)
    out = {}

    eqm = EquilibriumMatchingLoss(model=model, energy_type="dot")
    try:
        eqm(x, generator=make_generator(5))
        out["train_error"] = ""
    except RuntimeError as e:
        out["train_error"] = str(e)

    model.eval()
    ref.eval()
    eqm_ref = EquilibriumMatchingLoss(model=ref, energy_type="dot")
    val = eqm(x, generator=make_generator(5))
    ref_val = eqm_ref(x, generator=make_generator(5))
    out["eval_err"] = abs(val.item() - ref_val.item())
    save_result(tmpdir, rank, out)


def test_explicit_eqm_fails_fast_in_training_and_matches_in_eval():
    for res in spawn_dist(_eqm_explicit_worker):
        assert "DTensor" in res["train_error"], res
        assert res["eval_err"] < 1e-6, res


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DIM, 16), nn.SiLU(), nn.Linear(16, DIM))

    def forward(self, z):
        return self.net(z)


def _drifting_worker(rank, world_size, tmpdir):
    model, ref = _pair(Generator, world_size)
    z = _local_batch(rank)
    positive = torch.randn(2, 6, DIM).to(dist_device())
    negative = torch.randn(2, 3, DIM).to(dist_device())
    weight = torch.tensor([0.5, 1.5]).to(dist_device())
    loss_fn = DriftingLoss()
    loss = loss_fn(model(z).unflatten(0, (2, -1)), positive, negative, negative_weight=weight)
    loss.backward()
    ref_loss = loss_fn(ref(z).unflatten(0, (2, -1)), positive, negative, negative_weight=weight)
    ref_loss.backward()
    save_result(
        tmpdir,
        rank,
        {
            "loss_err": abs(loss.item() - ref_loss.item()),
            "grad_err": _grad_err(model, ref, world_size),
        },
    )


def test_drifting_loss_matches_unsharded_reference():
    for res in spawn_dist(_drifting_worker):
        assert res["loss_err"] < 1e-6, res
        assert res["grad_err"] < 1e-5, res


def _w_flow_worker(rank, world_size, tmpdir, reg_marginal):
    model, ref = _pair(Generator, world_size)
    z = _local_batch(rank)
    positive = torch.randn(2, 6, DIM).to(dist_device())
    unconditional = torch.randn(2, 3, DIM).to(dist_device())
    scale = torch.tensor([1.5, 2.5]).to(dist_device())
    with torch.no_grad():
        second_batch = model(torch.randn_like(z)).unflatten(0, (2, -1))
    loss_fn = WFlowLoss(reg_marginal=reg_marginal)
    loss = loss_fn(
        model(z).unflatten(0, (2, -1)), positive, second_batch, unconditional, guidance_scale=scale
    )
    loss.backward()
    ref_loss = loss_fn(
        ref(z).unflatten(0, (2, -1)), positive, second_batch, unconditional, guidance_scale=scale
    )
    ref_loss.backward()
    save_result(
        tmpdir,
        rank,
        {
            "loss_err": abs(loss.item() - ref_loss.item()),
            "grad_err": _grad_err(model, ref, world_size),
        },
    )


@pytest.mark.parametrize("reg_marginal", [None, 3.283], ids=["balanced", "unbalanced"])
def test_w_flow_loss_matches_unsharded_reference(reg_marginal):
    for res in spawn_dist(_w_flow_worker, args=(reg_marginal,)):
        assert res["loss_err"] < 1e-6, res
        assert res["grad_err"] < 1e-5, res


def _midpoint_target(x, positive):
    return 0.5 * (x + positive)


def _stop_gradient_worker(rank, world_size, tmpdir):
    model, ref = _pair(Generator, world_size)
    z = _local_batch(rank)
    positive = torch.randn(BATCH, DIM).to(dist_device())
    loss_fn = StopGradientLoss(_midpoint_target)
    loss = loss_fn(model(z), positive)
    loss.backward()
    ref_loss = loss_fn(ref(z), positive)
    ref_loss.backward()
    save_result(
        tmpdir,
        rank,
        {
            "loss_err": abs(loss.item() - ref_loss.item()),
            "grad_err": _grad_err(model, ref, world_size),
        },
    )


def test_stop_gradient_loss_matches_unsharded_reference():
    for res in spawn_dist(_stop_gradient_worker):
        assert res["loss_err"] < 1e-6, res
        assert res["grad_err"] < 1e-5, res


def _mixed_field_worker(rank, world_size, tmpdir):
    model, ref = _pair(FieldNet, world_size)
    x1 = _local_batch(rank)
    x0 = torch.randn_like(x1)
    t = torch.rand(BATCH).to(dist_device())
    t[-2:] = 1.0
    x_t, u_t = (1 - t[:, None]) * x0 + t[:, None] * x1, x1 - x0
    loss_fn = MixedFieldMatchingLoss(endpoint_penalty="in_batch")
    loss = loss_fn(model(x_t, t.clamp(max=0.8)), u_t, t)
    loss.backward()
    ref_loss = loss_fn(ref(x_t, t.clamp(max=0.8)), u_t, t)
    ref_loss.backward()
    save_result(
        tmpdir,
        rank,
        {
            "loss_err": abs(loss.item() - ref_loss.item()),
            "grad_err": _grad_err(model, ref, world_size),
        },
    )


def test_mixed_field_matching_loss_matches_unsharded_reference():
    for res in spawn_dist(_mixed_field_worker):
        assert res["loss_err"] < 1e-6, res
        assert res["grad_err"] < 1e-5, res
