# Integrators vs. the Exact Solution

Two animations of the position over time, one curve per integrator.

- `oscillator`: \(\ddot q = -q\) from \(q(0) = 1\), \(p(0) = 0\), with step
  0.13 for 2.5 periods. Forward Euler (`EulerMaruyamaIntegrator` without
  diffusion) gains energy and its amplitude grows; `HeunIntegrator` and
  `RK4Integrator` stay close to the exact solution \(\cos t\).
- `riemannian`: the non-separable Hamiltonian
  \(H(x, p) = x^2/2 + p^2/(2 M(x)) + \log M(x)/2\) with \(M(x) = 1 + x^2\), as
  in Riemann manifold HMC, with step 0.09 for 3 periods, against RK4 with a 20
  times smaller step. `GeneralisedLeapfrogIntegrator` takes the force and the
  velocity of \(H\); `LeapfrogIntegrator` takes only \(-U'(x)\) with unit mass,
  so it integrates the separable Hamiltonian \(x^2/2 + p^2/2\) instead.

Needs `numpy` and `matplotlib`; the MP4 needs `imageio-ffmpeg`, and the logo
in the header needs `cairosvg`.

Writes `assets/integrator_ode.{mp4,gif}` and `assets/integrator_rmhmc.{mp4,gif}`
next to the script; `--still` adds a PNG of the last frame.
