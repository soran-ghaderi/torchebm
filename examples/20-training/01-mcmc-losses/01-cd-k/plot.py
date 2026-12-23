"""Optional visualization for cd-k (needs: pip install matplotlib). Retrains, then plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from main import data, train
from torchebm.datasets import GridDataset

model = train()
grid = GridDataset(n_samples_per_dim=200, range_limit=2.5, noise=0.0)
gx, gy = grid.meshgrid()
with torch.no_grad():
    energy = model(grid.get_data()).reshape(gx.shape)

plt.figure(figsize=(4, 4), dpi=130)
plt.contourf(gx, gy, energy, levels=40, cmap="magma")
d = data.get_data().numpy()
plt.scatter(d[:, 0], d[:, 1], s=3, c="white", alpha=0.3)
plt.gca().set_aspect("equal")
plt.title("Learned energy (CD-10)")
plt.xticks([])
plt.yticks([])

out = Path(__file__).parent / "assets" / "output.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, bbox_inches="tight")
print(f"wrote {out}")
