# `torchebm.integrators`

Numerical integrators for ODEs, SDEs and Hamiltonian dynamics.

Integrators are lazy-loaded to avoid importing all 8 submodules at package import time. Direct imports still work: `from torchebm.integrators import LeapfrogIntegrator`.

Modules:

| Name | Description |
| --- | --- |
| `adaptive_heun` | Adaptive Heun (Heun-Euler 2(1)) integrator with embedded error estimate. |
| `bosh3` | Bogacki-Shampine 3(2) integrator with adaptive step-size control (FSAL). |
| `dopri` | Dormand-Prince 5(4) integrator with optional adaptive step-size control. |
| `euler_maruyama` | Euler-Maruyama and Backward (implicit) Euler-Maruyama integrators. |
| `heun` | Heun (improved Euler) integrator. |
| `integrator_utils` |  |
| `leapfrog` | Symplectic leapfrog (Störmer-Verlet) integrator for Hamiltonian dynamics. |
| `midpoint` | Explicit midpoint second-order Runge-Kutta integrator. |
| `rk4` | Classical 4<sup>th</sup>-order Runge-Kutta integrator (fixed step). |
