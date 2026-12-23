r"""Compare field and energy models on Two Moons.

One network predicts a vector field directly. The other learns an energy
whose negative gradient gives the field. The last experiment starts
particles close together and measures how much pairwise repulsion spreads them out.
"""

import os

import torch

from torchebm.datasets import TwoMoonsDataset
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import EquilibriumMatchingLoss
from torchebm.models import MLP, RepulsiveInteraction, energy_gradient
from torchebm.samplers import GradientDescentSampler, ODESampler

SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
N_STEPS = 20 if SMOKE else 2000
N_GEN = 128 if SMOKE else 2000


def train(model, steps=N_STEPS):
    """Regress the model's output onto c(t) u_t along the linear path."""
    torch.manual_seed(0)
    data = TwoMoonsDataset(n_samples=4000, noise=0.05, seed=0)
    path = LinearInterpolant()
    loss_fn = EquilibriumMatchingLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        x1 = data.get_batch(256)
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1))
        x_t, u_t = path(x0, x1, t)
        if model.prediction_type == "energy":
            x_t.requires_grad_()
            field = -energy_gradient(model(x_t), x_t, create_graph=True)
        else:
            field = model(x_t)
        loss = loss_fn(field, u_t, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return data


if __name__ == "__main__":
    model = MLP(in_dim=2, depth=2, conditioning=None)
    data = train(model)
    x0 = torch.randn(N_GEN, 2)

    samples_ode = ODESampler(integrator="euler")(model, x0, n_steps=100)
    samples_gd = GradientDescentSampler(step_size=0.05, prediction_type="velocity")(
        model, x0, n_steps=200
    )

    print(f"implicit + ODE   median dist to data: {data.nearest_distances(samples_ode).median():.3f}")
    print(f"implicit + GD    median dist to data: {data.nearest_distances(samples_gd).median():.3f}")

    energy_model = MLP(in_dim=2, depth=2, conditioning=None, prediction_type="energy")
    train(energy_model)
    samples_energy = GradientDescentSampler(step_size=0.02)(energy_model, x0, n_steps=300)
    print(f"explicit + GD    median dist to data: {data.nearest_distances(samples_energy).median():.3f}")

    x_seed = torch.tensor([0.5, 1.6]) + 1e-3 * torch.randn(64, 2)
    interaction_model = RepulsiveInteraction(energy_model, sigma_w=4.5, strength=0.5)
    samples_repulsive = GradientDescentSampler(step_size=0.01)(interaction_model, x_seed, n_steps=200)
    samples_plain = GradientDescentSampler(step_size=0.01)(energy_model, x_seed, n_steps=200)
    print(f"Plain spread: {samples_plain.std(dim=0).mean():.3f}")
    print(f"Repulsive spread: {samples_repulsive.std(dim=0).mean():.3f}")
