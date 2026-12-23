"""Optional visualization for energy-matching-2d (needs: pip install matplotlib). Retrains, then plots."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch

from main import LANGEVIN_STEPS, device, train
from torchebm.datasets import GridDataset

model, sampler = train()
samples = sampler(model, torch.randn(3000, 2, device=device), n_steps=LANGEVIN_STEPS)

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
RED = "#e34948"
FIELD = LinearSegmentedColormap.from_list(
    "energy",
    ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.edgecolor": GRID, "axes.titlesize": 10,
    "axes.titleweight": "semibold", "axes.titlecolor": INK,
})

grid = GridDataset(
    n_samples_per_dim=200, bounds=((-1.6, 2.6), (-1.3, 1.8)), noise=0.0
)
gx, gy = grid.meshgrid()
with torch.no_grad():
    e = model(grid.get_data().to(device)).reshape(gx.shape).cpu()

fig, ax = plt.subplots(figsize=(4.6, 3.4), dpi=130)
cs = ax.contourf(gx, gy, e, levels=40, cmap=FIELD)
s = samples.cpu().numpy()
ax.scatter(s[:, 0], s[:, 1], s=3, c=RED, alpha=0.4, lw=0)
ax.set_aspect("equal")
ax.set_xlim(*grid.bounds[0])
ax.set_ylim(*grid.bounds[1])
ax.set_title("Energy Matching: V(x) and samples")
ax.set_xticks([])
ax.set_yticks([])
cbar = fig.colorbar(cs, ax=ax, shrink=0.85, pad=0.02)
cbar.set_label("V(x)", color=INK2, fontsize=8)
cbar.ax.tick_params(labelsize=7, colors=INK2)
cbar.outline.set_edgecolor(GRID)

out = Path(__file__).parent / "assets" / "output.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight")
print(f"wrote {out}")
