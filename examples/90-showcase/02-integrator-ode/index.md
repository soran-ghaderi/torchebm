# Why Solver Choice Matters

**If a sampler follows the wrong path, will smaller steps fix it?**
TorchEBM uses integrators to advance a flow or propose a move in Hamiltonian
Monte Carlo (HMC). These two experiments isolate that step so you can check
the path without training a model or running a full sampling chain.

## When smaller steps help

A harmonic oscillator starts at rest at \(q=1\). Its position is
\(q(t)=\cos(t)\), so it should stay between −1 and 1 forever.

Watch the peaks of the Euler curve grow. At the default step size of 0.13,
Euler ends near **−2.75** after 2.5 cycles. Heun and RK4 both end near **−1**.
These are three ways to solve the same equation. In a flow sampler, the same
choice affects how closely samples follow the model’s velocity field.

Try `--scene oscillator --h 0.065` and compare the printed maximum position
error. Halving the step cuts Euler’s error from about 1.75 to 0.67.

## When smaller steps cannot help

In Riemannian HMC, mass can change with position. Here \(M(x)=1+x^2\), so
the same momentum moves a particle more slowly as it gets farther from zero.

- `GeneralisedLeapfrogIntegrator` uses the position-dependent velocity and
  force. Its curve closely follows a reference computed with RK4 at one
  twentieth of the step size.
- `LeapfrogIntegrator` uses a constant mass of one in this example. Its curve
  separates from the reference because it solves a different equation.
  Smaller steps would trace that different path more accurately.

Try `--scene riemannian` to see this comparison alone. The gap between the
curves shows why the integrator must match the model’s equations.

## Run options

Install `numpy` and `matplotlib` alongside TorchEBM. The script saves both
animations in `assets/` beside the script. Use `--no-mp4` for GIFs only, or
install `imageio-ffmpeg` for MP4. Add `--still` for the final frames as PNGs.
The optional `cairosvg` package renders the logo in the header.
