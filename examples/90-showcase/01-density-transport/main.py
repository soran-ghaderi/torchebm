r"""Annealed Langevin dynamics on an image density.

The grayscale image, after a gamma of 2.2, is an unnormalized density rho(x) on
[-1, 1]^2 and the energy is E(x) = -log rho(x), read by bilinear interpolation
so autograd gives the score. 11,000 particles start uniform on the square, and
LangevinDynamics samples them in six stages, with the image blurred by a
Gaussian of radius 36 px down to 0.5 px and the step size and noise scale
decreasing. --target selects the image: logo is rendered locally; galaxy,
neuron and starry_night are downloaded from Wikimedia Commons. The GIF is
written to assets/ next to this script.

Run:
    python main.py --target logo
    python main.py --target galaxy
    python main.py --target neuron
    python main.py --target starry_night
    python main.py --target all
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image, ImageFilter

from torchebm.core import BaseModel
from torchebm.samplers import LangevinDynamics

OUT = Path(__file__).resolve().parent / "assets"
CACHE = OUT / "_targets"
CACHE.mkdir(parents=True, exist_ok=True)

_UA = "Mozilla/5.0 (X11; Linux x86_64) torchebm-density-transport"

_FP = "https://commons.wikimedia.org/wiki/Special:FilePath/"
REMOTE = {
    "galaxy": _FP + "NGC_4414_%28NASA-med%29.jpg?width=720",
    "neuron": _FP + "GFPneuron.png?width=720",
    "starry_night": _FP + "Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg?width=900",
}

GRID = 256


def _download(url: str, dst: Path) -> Path:
    if dst.exists():
        return dst
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        dst.write_bytes(r.read())
    return dst


def _render_wordmark() -> Image.Image:
    """Render the ' ∇ TorchEBM ' wordmark to a grayscale image via matplotlib."""
    fig = plt.figure(figsize=(6, 6), dpi=GRID // 6)
    fig.patch.set_facecolor("black")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("black")
    ax.axis("off")
    ax.text(
        0.5, 0.60, r"$\nabla$", color="white", fontsize=104,
        ha="center", va="center", fontweight="bold",
    )
    ax.text(
        0.5, 0.30, "TorchEBM", color="white", fontsize=58,
        ha="center", va="center", fontweight="bold", family="DejaVu Sans",
    )
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    plt.close(fig)
    return Image.fromarray(buf[..., :3]).convert("L")


def load_density(target: str) -> np.ndarray:
    """Return a (GRID, GRID) float array in [0, 1]; bright = high density.

    Every bundled target reads as bright-on-dark already. Contrast is
    normalised, a gamma of 2.2 lowers the density of dark pixels relative to
    bright ones, a floor of 0.0015 keeps the density positive everywhere, and
    the array is flipped so image row 0 (top) maps to +y (math convention).
    """
    if target == "logo":
        img = _render_wordmark()
    else:
        if target not in REMOTE:
            raise ValueError(f"unknown target {target!r}")
        path = _download(REMOTE[target], CACHE / f"{target}.img")
        img = Image.open(path).convert("L")

    img = img.resize((GRID, GRID), Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    a = np.power(a, 2.2)
    a = 0.0015 + 0.9985 * a
    return np.flipud(a).copy()


def blurred(density: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0:
        return density
    img = Image.fromarray((density * 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(radius=sigma_px))
    out = np.asarray(img, dtype=np.float32) / 255.0
    return (0.0015 + 0.9985 * (out - out.min()) / (out.max() - out.min() + 1e-8))


class ImageDensity(BaseModel):
    r"""Energy E(x) = -log rho(x) from an image density via bilinear sampling.

    The density grid is held as a (1, 1, H, W) buffer. For a batch of points in
    the box [-1, 1]^2, `grid_sample` performs a differentiable bilinear lookup,
    so autograd supplies the score \nabla_x log rho(x) that the sampler needs.
    """

    def __init__(self, density: np.ndarray, temperature: float = 1.0):
        super().__init__()
        grid = torch.from_numpy(density).float()[None, None]
        self.register_buffer("grid", grid)
        self.temperature = float(temperature)

    def set_density(self, density: np.ndarray) -> None:
        self.grid.copy_(torch.from_numpy(density).float()[None, None].to(self.grid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        samp = x.view(1, n, 1, 2)
        dens = F.grid_sample(
            self.grid, samp, mode="bilinear",
            padding_mode="border", align_corners=True,
        ).view(n)
        return -torch.log(dens.clamp_min(1e-6)) / self.temperature


def transport(density: np.ndarray, device: str, n_particles: int = 11000):
    """Return a (frames, n_particles, 2) trajectory of the particles.

    Stages of (blur in px, step_size, noise_scale, steps, thin), from coarse to
    fine: at a blur of 36 px the score is nonzero over the whole box, and the
    later stages use less blur and a smaller noise scale. The
    particles start uniform on the box.
    """
    torch.manual_seed(0)
    model = ImageDensity(blurred(density, 36.0)).to(device)
    # As strokes sharpen, take smaller steps across them while keeping enough
    # noise for particles to spread along each stroke.
    stages = [
        (36.0, 2e-3, 0.75, 200, 4),
        (16.0, 6.5e-4, 0.70, 200, 4),
        (7.0, 2.5e-4, 0.64, 220, 4),
        (3.0, 8e-5, 0.61, 240, 4),
        (1.2, 2.5e-5, 0.60, 260, 4),
        (0.5, 9e-6, 0.57, 300, 4),
    ]

    x = 2.0 * torch.rand(n_particles, 2, device=device) - 1.0
    frames = [x.unsqueeze(0)]

    for sigma, step_size, noise_scale, n_steps, thin in stages:
        model.set_density(blurred(density, sigma))
        sampler = LangevinDynamics(step_size=step_size, noise_scale=noise_scale)
        trajectory = sampler(model, x, n_steps=n_steps, return_trajectory=True)
        trajectory = trajectory[:, thin - 1 :: thin].clamp_(-1, 1)
        frames.append(trajectory.transpose(0, 1).contiguous())
        x = trajectory[:, -1].contiguous()

    return torch.cat(frames).cpu().numpy()


def render(frames: np.ndarray, density: np.ndarray, out_path: Path, title: str):
    """Animate the particles over the faint target density and save a GIF."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.facecolor": "#0b0b0f",
        "savefig.facecolor": "#0b0b0f",
    })
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=170)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_facecolor("#0b0b0f")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.imshow(
        density, extent=(-1, 1, -1, 1), origin="lower",
        cmap="magma", alpha=0.22, zorder=0, interpolation="bilinear",
    )

    scat = ax.scatter(
        frames[0][:, 0], frames[0][:, 1], s=1.6, c="#ffd27f",
        alpha=0.5, linewidths=0, zorder=2,
    )
    tag = ax.text(
        0.5, 0.045, title, transform=ax.transAxes, color="#f5f5f7",
        ha="center", va="center", fontsize=15, fontweight="bold", alpha=0.92,
    )
    sub = ax.text(
        0.5, 0.012, f"Langevin sampling · {frames.shape[1]:,} points move toward bright regions",
        transform=ax.transAxes, color="#9aa0aa", ha="center", va="center",
        fontsize=8.5,
    )

    n = len(frames)

    def update(i):
        pts = frames[i]
        scat.set_offsets(pts)
        prog = i / (n - 1)
        scat.set_alpha(0.4 + 0.35 * prog)
        return scat, tag, sub

    anim = FuncAnimation(fig, update, frames=n, interval=40, blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=PillowWriter(fps=25))
    plt.close(fig)
    print(f"wrote {out_path}  ({n} frames)")


TITLES = {
    "logo": "∇ TorchEBM",
    "galaxy": "NGC 4414",
    "neuron": "Cortical neuron",
    "starry_night": "The Starry Night",
}


def run(target: str, device: str):
    density = load_density(target)
    frames = transport(density, device=device)
    # Count points whose nearest pixel has more than half the peak target weight.
    pixels = np.rint((frames[[0, -1]] + 1) * (GRID - 1) / 2).astype(int)
    weights = density[pixels[..., 1], pixels[..., 0]]
    start, end = (weights > 0.5 * density.max()).mean(axis=1)
    print(f"{target} · points on bright pixels: {start:.1%} → {end:.1%}")
    render(frames, density, OUT / f"density_transport_{target}.gif", TITLES[target])


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--target",
        default="logo",
        choices=["logo", "galaxy", "neuron", "starry_night", "all"],
    )
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = p.parse_args()

    targets = ["logo", "galaxy", "neuron", "starry_night"] if args.target == "all" else [args.target]
    for t in targets:
        run(t, args.device)


if __name__ == "__main__":
    main()
