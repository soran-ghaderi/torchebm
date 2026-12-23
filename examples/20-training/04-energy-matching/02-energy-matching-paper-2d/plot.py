"""Figure suite for energy-matching-paper-2d (needs: pip install matplotlib). Retrains, then plots.

Shared visual system: energy is a light-to-dark blue field (low energy recedes
into the surface so samples read instantly), data is blue, everything the model
produces is red, references (source, off-manifold) are gray.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch

from main import LANGEVIN_STEPS, data, device, hessian_eigs, source, train
from torchebm.datasets import GridDataset
from torchebm.losses import compute_flow_weight
from torchebm.models import RepulsiveInteraction

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, RED, GRAY = "#2a78d6", "#e34948", "#898781"
FIELD = LinearSegmentedColormap.from_list(
    "energy",
    ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlecolor": INK,
    "legend.frameon": False,
})

assets = Path(__file__).parent / "assets"
assets.mkdir(parents=True, exist_ok=True)
model, sampler, hold = train()
x_init = source.get_batch(3000, replacement=False)
trajectory = sampler(model, x_init, n_steps=LANGEVIN_STEPS, return_trajectory=True)
samples = trajectory[:, -1]

grid = GridDataset(
    n_samples_per_dim=220, bounds=((-3.2, 3.6), (-3.0, 3.2)), noise=0.0
)
gx, gy = grid.meshgrid()
with torch.no_grad():
    energy = model(grid.get_data().to(device)).reshape(gx.shape).cpu()


def field(ax):
    cs = ax.contourf(gx, gy, energy, levels=40, cmap=FIELD)
    flat(ax)
    return cs


def flat(ax):
    ax.set_aspect("equal")
    ax.set_xlim(*grid.bounds[0])
    ax.set_ylim(*grid.bounds[1])
    ax.set_xticks([])
    ax.set_yticks([])


fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=130)
flat(axes[0])
axes[0].scatter(*source.get_data().cpu().T, s=2, c=GRAY, label="source: 8 Gaussians")
axes[0].scatter(*data.get_data().cpu().T, s=2, c=BLUE, label="data: two moons")
axes[0].legend(loc="upper right", fontsize=7, markerscale=3)
axes[0].set_title("The paper's toy datasets")
cs = field(axes[1])
axes[1].scatter(*samples.cpu().T, s=2.5, c=RED, alpha=0.4, lw=0)
axes[1].set_title("Learned potential V(x) and samples")
cbar = fig.colorbar(cs, ax=axes[1], shrink=0.85, pad=0.02)
cbar.set_label("V(x)", color=INK2, fontsize=8)
cbar.ax.tick_params(labelsize=7, colors=INK2)
cbar.outline.set_edgecolor(GRID)
field(axes[2])
paths = trajectory[:40].cpu()
axes[2].scatter(*paths[:, 0].T, s=10, c=GRAY, zorder=3, label="start (source)")
for path in paths:
    axes[2].plot(path[:, 0], path[:, 1], lw=0.7, c=RED, alpha=0.35)
axes[2].scatter(*paths[:, -1].T, s=10, c=RED, zorder=3, label="end (sample)")
axes[2].legend(loc="upper right", fontsize=7)
axes[2].set_title("Transport trajectories")
fig.tight_layout()
fig.savefig(assets / "output.png", bbox_inches="tight")

fig, axes = plt.subplots(1, 6, figsize=(16, 3), dpi=130)
for ax, t in zip(axes, (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    idx = min(int(t * LANGEVIN_STEPS), LANGEVIN_STEPS - 1)
    field(ax)
    ax.scatter(*trajectory[:, idx].cpu().T, s=1.5, c=RED, alpha=0.35, lw=0)
    ax.set_title(f"t = {t:.1f}", fontsize=9)
fig.tight_layout()
fig.savefig(assets / "evolution.png", bbox_inches="tight")

t_axis = torch.linspace(0, 1.3, 400)
temperature = sampler.get_schedulers()["noise_scale"]
eps = temperature.epsilon_at(t_axis)
gate = compute_flow_weight(t_axis, cutoff=temperature.tau_star)
fig, ax = plt.subplots(figsize=(5, 3), dpi=130)
ax.plot(t_axis, eps, color=RED, label=r"temperature $\epsilon(t)$", lw=2)
ax.plot(t_axis, gate * temperature.epsilon_max, color=BLUE, label=r"flow gate $w(t)$ (scaled)", lw=2, ls="--")
ax.axvline(temperature.tau_star, c=GRAY, lw=0.8, ls=":")
ax.text(temperature.tau_star, 1.05 * temperature.epsilon_max, r"$\tau^*$", ha="center", color=INK2)
ax.set_xlabel("t")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.legend(fontsize=8, loc="center left")
fig.tight_layout()
fig.savefig(assets / "schedule.png", bbox_inches="tight")

eig_data = hessian_eigs(model, data.get_data()[:512]).cpu()
box = torch.rand(512, 2, device=device) * 4.0 - torch.tensor([1.5, 1.5], device=device)
eig_box = hessian_eigs(model, box).cpu()
rank = (eig_data > 0.3 * eig_data[:, 1:].clamp(min=1e-6)).sum(dim=1)
lid_mean = (2.0 - rank.float()).mean()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=130)
axes[0].scatter(eig_box[:, 0], eig_box[:, 1], s=5, c=GRAY, label="off-manifold", lw=0)
axes[0].scatter(eig_data[:, 0], eig_data[:, 1], s=5, c=BLUE, label="data points", lw=0)
axes[0].set_xlabel(r"$\lambda_1(\nabla^2 V)$")
axes[0].set_ylabel(r"$\lambda_2(\nabla^2 V)$")
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].legend(fontsize=8)
axes[0].set_title(f"Hessian spectrum (data LID $\\approx$ {lid_mean:.2f}, dim 1)")
bins = torch.linspace(-5, 25, 60).tolist()
axes[1].hist(eig_box[:, 1], bins=bins, alpha=0.85, label="off-manifold", color=GRAY)
axes[1].hist(eig_data[:, 1], bins=bins, alpha=0.85, label="data", color=BLUE)
axes[1].set_xlabel(r"stiff eigenvalue $\lambda_2(\nabla^2 V)$")
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].legend(fontsize=8)
axes[1].set_title("Normal-direction stiffness on vs off manifold")
fig.tight_layout()
fig.savefig(assets / "lid.png", bbox_inches="tight")

x_seed = data.get_data()[:1].expand(64, -1).contiguous()
samples_plain = hold(model, x_seed, n_steps=LANGEVIN_STEPS)
interaction_model = RepulsiveInteraction(model, sigma_w=4.0, strength=0.15)
samples_repulsive = hold(interaction_model, x_seed, n_steps=LANGEVIN_STEPS)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=130)
for ax, pts, title in (
    (axes[0], samples_plain, "64 chains from one seed: plain V"),
    (axes[1], samples_repulsive, "with repulsive interaction W"),
):
    field(ax)
    ax.scatter(*pts.cpu().T, s=12, c=RED, alpha=0.85, lw=0)
    ax.scatter(
        *x_seed[:1].cpu().T, marker="*", s=170, c=INK,
        edgecolors=SURFACE, linewidths=0.8, zorder=3,
    )
    ax.set_title(title, fontsize=9)
fig.tight_layout()
fig.savefig(assets / "repulsion.png", bbox_inches="tight")

print(f"wrote 5 figures to {assets}")
