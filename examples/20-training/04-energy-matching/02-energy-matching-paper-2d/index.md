# Energy Matching: the Paper's 2D Experiments

Reproduces the 2D experiments of [Energy Matching (arXiv:2504.10612)](https://arxiv.org/abs/2504.10612)
on the paper's own toy datasets: a single time-invariant potential
\(V(x)\) transports an 8-Gaussian ring onto two moons, then samples its
Boltzmann density near the data. `main.py` reports the median distance to
the data, local dimension and sample diversity.

`plot.py` runs the same training loop and renders five figures.

- **Transport trajectories** show how the learned energy moves samples from
  the Gaussian mixture to the two moons.
- **Sample evolution along the SDE**: deterministic transport below
  \(\tau^*\), Langevin dynamics with a rising temperature after it.
- **The two-regime schedule**: temperature \(\epsilon(t)\) and the flow-loss
  time gate \(w(t)\).
- **Local intrinsic dimension**: the Hessian of \(V\) at data points has one
  flat (tangent) and one stiff (normal) direction, so
  \(\mathrm{LID} = d - \mathrm{rank}(\nabla^2 V) \approx 1\) on the moons.
- **Diverse generation**: 64 Langevin chains started from a single point,
  without and with the paper's repulsive interaction energy \(W\).
