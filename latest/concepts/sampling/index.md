# Sampling

## Initial distributions

Draw initial states \\(X\_0 \\sim p\_0\\). For transport, use the source distribution from training. For an equilibrium sampler, initialization affects how quickly the chain approaches the target.

## Transition dynamics

A transition kernel gives the distribution of the next state given the current one.

\\\[ X\_{k+1} \\sim K\_{\\theta,k}(X\_k,\\cdot). \\\]

**Equilibrium.** The chain should converge to \\(p\_\\theta\\) from the chosen initial distribution. At equilibrium, a transition preserves \\(p\_\\theta\\).

\\\[ p\_\\theta K\_\\theta = p\_\\theta. \\\]

**Transport.** Compose transitions to move the source distribution toward the target. After \\(N\\) steps, the output distribution is

\\\[ p\_N = p\_0 K\_{\\theta,0}\\cdots K\_{\\theta,N-1}. \\\]

A one-step generator applies a single learned map, \\(X\_1=T\_\\theta(X\_0)\\).

For an iterative sampler, each row of `x0` holds one initial state.

Python

```python
model.eval()
samples = sampler(model, x0, n_steps=steps)
```

## Numerical integration

When the model specifies continuous dynamics, an integrator approximates each transition over a time interval. A learned map can advance the state directly.

**Fixed steps** follow a prescribed time grid. **Adaptive steps** adjust the step size using a local error estimate.

One step can evaluate the model several times. When comparing solvers, check sample quality at the same number of function evaluations (NFE).

[Sampling examples](<https://soran-ghaderi.github.io/torchebm/latest/examples/10-sampling/index.md>) · [Training](<https://soran-ghaderi.github.io/torchebm/latest/concepts/training/index.md>)

**Samplers**

| Class | Summary |
| --- | --- |
| [`LangevinDynamics`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/samplers/langevin_dynamics/index.md#torchebm.samplers.langevin_dynamics.LangevinDynamics> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>LangevinDynamics</code>") | Langevin Dynamics sampler. |
| [`HamiltonianMonteCarlo`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/samplers/hmc/index.md#torchebm.samplers.hmc.HamiltonianMonteCarlo> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>HamiltonianMonteCarlo</code>") | Hamiltonian Monte Carlo sampler. |
| [`RiemannianManifoldHMC`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/samplers/hmc/index.md#torchebm.samplers.hmc.RiemannianManifoldHMC> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>RiemannianManifoldHMC</code>") | Riemannian Manifold Hamiltonian Monte Carlo (RMHMC). |
| [`GradientDescentSampler`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/samplers/gradient_descent/index.md#torchebm.samplers.gradient_descent.GradientDescentSampler> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>GradientDescentSampler</code>") | Gradient descent sampler for energy-based models. |
| [`NesterovSampler`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/samplers/gradient_descent/index.md#torchebm.samplers.gradient_descent.NesterovSampler> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>NesterovSampler</code>") | Nesterov accelerated gradient sampler for energy-based models. |
| [`FlowSampler`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/samplers/flow/index.md#torchebm.samplers.flow.FlowSampler> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>FlowSampler</code>") | Sampler for flow-based and diffusion generative models. |
| [`FlowMapSampler`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/samplers/flow_map/index.md#torchebm.samplers.flow_map.FlowMapSampler> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>FlowMapSampler</code>") | Sampler for flow-map models, for one-step and few-step generation. |
| [`MixedFieldSampler`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/samplers/mixed_field/index.md#torchebm.samplers.mixed_field.MixedFieldSampler> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>MixedFieldSampler</code>") | Sampler for mixed-field matching models (Ghaderi et al., 2026, Algorithm 2). |

**Integrators**

| Class | Summary |
| --- | --- |
| [`EulerMaruyamaIntegrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/euler_maruyama/index.md#torchebm.integrators.euler_maruyama.EulerMaruyamaIntegrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>EulerMaruyamaIntegrator</code>") | Euler-Maruyama integrator for Itô SDEs and ODEs. |
| [`BackwardEulerMaruyamaIntegrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/euler_maruyama/index.md#torchebm.integrators.euler_maruyama.BackwardEulerMaruyamaIntegrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>BackwardEulerMaruyamaIntegrator</code>") | Backward (implicit) Euler-Maruyama integrator for Itô SDEs and ODEs. |
| [`HeunIntegrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/heun/index.md#torchebm.integrators.heun.HeunIntegrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>HeunIntegrator</code>") | Heun integrator (predictor-corrector) for Itô SDEs and ODEs. |
| [`LeapfrogIntegrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/leapfrog/index.md#torchebm.integrators.leapfrog.LeapfrogIntegrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>LeapfrogIntegrator</code>") | Symplectic leapfrog (Störmer–Verlet) integrator for Hamiltonian dynamics. |
| [`GeneralisedLeapfrogIntegrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/leapfrog/index.md#torchebm.integrators.leapfrog.GeneralisedLeapfrogIntegrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>GeneralisedLeapfrogIntegrator</code>") | Generalised leapfrog (Störmer–Verlet) integrator for non-separable Hamiltonian dynamics. |
| [`Dopri5Integrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/dopri/index.md#torchebm.integrators.dopri.Dopri5Integrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>Dopri5Integrator</code>") | Dormand-Prince 5(4) explicit Runge-Kutta integrator. |
| [`Dopri8Integrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/dopri/index.md#torchebm.integrators.dopri.Dopri8Integrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>Dopri8Integrator</code>") | Dormand-Prince 8(7) explicit Runge-Kutta integrator. |
| [`RK4Integrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/rk4/index.md#torchebm.integrators.rk4.RK4Integrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>RK4Integrator</code>") | Classical 4<sup>th</sup>-order Runge-Kutta integrator. |
| [`RK438Integrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/rk4/index.md#torchebm.integrators.rk4.RK438Integrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>RK438Integrator</code>") | Kutta's ⅜-rule 4<sup>th</sup>-order Runge-Kutta integrator. |
| [`MidpointIntegrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/midpoint/index.md#torchebm.integrators.midpoint.MidpointIntegrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>MidpointIntegrator</code>") | Explicit midpoint (RK2) integrator. |
| [`AdaptiveHeunIntegrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/adaptive_heun/index.md#torchebm.integrators.adaptive_heun.AdaptiveHeunIntegrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>AdaptiveHeunIntegrator</code>") | Adaptive Heun (Heun-Euler) 2(1) explicit Runge-Kutta integrator. |
| [`Bosh3Integrator`](<https://soran-ghaderi.github.io/torchebm/latest/api/torchebm/integrators/bosh3/index.md#torchebm.integrators.bosh3.Bosh3Integrator> "<code class=\"doc-symbol doc-symbol-heading doc-symbol-class\"></code>            <code>Bosh3Integrator</code>") | Bogacki-Shampine 3(2) explicit Runge-Kutta integrator. |
