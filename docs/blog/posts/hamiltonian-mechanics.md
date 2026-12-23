---
title: Hamiltonian Mechanics
date: 2025-03-10
authors: 
  - soran-ghaderi
tags:
  - hamiltonian
  - sampling
pin: true
links:
  - Google Scholar: https://scholar.google.com/citations?user=-2N2iKcAAAAJ&hl=en&authuser=5
  - ResearchGate: https://www.researchgate.net/profile/Soran-Ghaderi?ev=hdr_xprf
draft: false
categories:
  - Research
  - Tutorials
---

# Hamiltonian Mechanics

Hamiltonian mechanics describes the motion of a physical system in terms
of position and momentum. The same equations can be used to sample from
a probability distribution.

<figure class="article-figure">
  <img src="../../assets/images/blog/hamiltonian/non-L-pendulum.png" alt="Pendulum phase portrait with closed orbits around the origin and rotating trajectories outside the separatrix." width="1600" height="1120">
  <figcaption><strong>Figure 1.</strong> Phase portrait of a pendulum. Each curve represents a constant energy level. The red curve separates oscillatory and rotational motion.</figcaption>
</figure>

<!-- more -->

In generative modelling, an energy-based model assigns a scalar energy
to each input. Inputs with lower energy have higher probability density.
An energy minimum corresponds to a mode of the distribution. To sample
from the distribution, we need to visit each region in proportion to
its probability mass.

Hamiltonian Monte Carlo (HMC) treats the input as a position, introduces
an auxiliary momentum variable and simulates Hamiltonian dynamics to
propose a new position. The accuracy of the numerical simulation affects
how often HMC accepts a proposal. The duration of the simulation affects
the dependence between successive samples.

We first derive Hamilton's equations and examine the quantities they
preserve. We then use the exact solution of the harmonic oscillator
to study these two effects separately.

## Position, momentum and energy

Consider an oscillating pendulum. It passes through its equilibrium
position twice per period, with opposite velocities. To predict its
subsequent motion, we need both its position and its velocity.

For a particle of mass \(m\) moving in one dimension, let \(x\) denote
position, \(v=dx/dt\) velocity and \(p=mv\) momentum. The pair \((x,p)\)
specifies the state of the particle. The set of all such pairs is called
**phase space**.

The potential energy \(E(x)\) depends on position and the kinetic energy
\(K(p)=p^2/(2m)\) depends on momentum. For this system, the **Hamiltonian**
is their sum.

\[
H(x,p)=E(x)+\frac{p^2}{2m}.
\]

The force is the negative gradient of the potential energy. In one
dimension, \(\nabla_x E\) is the derivative of \(E\) with respect to
\(x\). For a vector \(x\), the gradient is the vector of partial
derivatives with respect to its coordinates.

By Newton's second law, the rate of change of momentum equals the force.
Together with \(v=p/m\), this gives the following equations for the
state \((x_t,p_t)\) at time \(t\).

\[
\begin{aligned}
\frac{dx_t}{dt} &= p_t/m,\\
\frac{dp_t}{dt} &= -\nabla_x E(x_t).
\end{aligned}
\]

Both equations follow from the Hamiltonian. Its gradient with respect
to momentum gives the velocity. Its negative gradient with respect to
position gives the force. In this form, the equations are known as
**Hamilton's equations**.

\[
\begin{aligned}
\frac{dx_t}{dt} &= \nabla_p H(x_t,p_t),\\
\frac{dp_t}{dt} &= -\nabla_x H(x_t,p_t).
\end{aligned}
\]

??? note "Deriving momentum from the Lagrangian"
    For a particle with velocity \(v\), the Lagrangian is the difference
    between kinetic and potential energy, \(\mathcal L(x,v)=mv^2/2-E(x)\).
    Differentiating with respect to velocity gives the momentum
    \(p=\nabla_v\mathcal L(x,v)=mv\). The Legendre transform expresses
    the same dynamics in terms of \(x\) and \(p\).

    \[
    \begin{aligned}
    H(x,p)&=pv-\mathcal L(x,v)\\
          &=\frac{p^2}{2m}+E(x).
    \end{aligned}
    \]

### The pendulum in phase space

For a pendulum, \(x\) denotes the angular displacement from the stable
equilibrium and \(p\) denotes angular momentum. In dimensionless units,
we can write the Hamiltonian as

\[
H(x,p)=\tfrac12p^2-\cos x.
\]

The angular velocity is \(p\) and the restoring torque is \(-\sin x\).
Consider the initial condition \(x_0=0\), \(p_0=1.5\) in Figure 2.
As the angle increases, kinetic energy decreases and potential energy
increases by the same amount. At the turning point, \(p=0\). The torque
then accelerates the pendulum towards equilibrium. At the next crossing
of \(x=0\), the momentum is \(p=-1.5\).

<figure class="article-figure">
  <video controls muted loop playsinline preload="metadata" width="3600" height="1400" aria-label="Motion of a pendulum and its trajectory in phase space">
    <source src="../../assets/images/blog/hamiltonian/pendulum_phase_space.mp4" type="video/mp4">
    <a href="../../assets/images/blog/hamiltonian/pendulum_phase_space.mp4">Watch the pendulum animation</a>
  </video>
  <figcaption><strong>Figure 2.</strong> One period of oscillation. The two equilibrium crossings in the pendulum motion (right) correspond to the states (0, 1.5) and (0, −1.5) in phase space (left).</figcaption>
</figure>

The unstable equilibrium at \(x=\pi\), \(p=0\) has energy \(H=1\).
For \(-1<H<1\), the pendulum oscillates about a stable equilibrium.
For \(H>1\), it rotates continuously. The boundary between these
regimes at \(H=1\) is the **separatrix**, shown in red in Figure 1.

### The harmonic oscillator

For small angular displacements, \(\sin x\approx x\). With this
approximation, the pendulum obeys the same equations as a unit mass
attached to a spring of unit stiffness. This system is the **harmonic
oscillator**. Omitting an additive constant in the energy gives

\[
H(x,p)=\tfrac12(x^2+p^2).
\]

Hamilton's equations reduce to \(dx_t/dt=p_t\) and \(dp_t/dt=-x_t\).
The phase-space velocity \((p,-x)\) is perpendicular to the position
vector \((x,p)\). Every nonzero trajectory is a circle with period
\(2\pi\).

For initial state \((x_0,p_0)\), the exact solution is

\[
\begin{aligned}
x_t &= x_0\cos t + p_0\sin t,\\
p_t &= p_0\cos t - x_0\sin t.
\end{aligned}
\]

After a quarter period, \(x_{\pi/2}=p_0\). After a full period,
\(x_{2\pi}=x_0\), independently of \(p_0\). This dependence on integration
time determines whether sampling a new momentum changes the position
in HMC.

## Conservation laws

For the harmonic oscillator, the squared radius of each circular
trajectory equals \(2H\). More generally, any smooth Hamiltonian with
no explicit time dependence is constant along its trajectories.
By the chain rule,

\[
\begin{aligned}
\frac{dH}{dt}
&= \nabla_x H\cdot\frac{dx_t}{dt} \\
&\quad + \nabla_p H\cdot\frac{dp_t}{dt}.
\end{aligned}
\]

Substituting Hamilton's equations gives two terms of equal magnitude
and opposite sign, so \(dH/dt=0\).

For sampling, we also need to know how the dynamics affect the density
of a set of initial states. If a region contracts to half its volume
while retaining the same probability mass, its average probability
density doubles.

**Liouville's theorem** states that Hamiltonian dynamics preserve
phase-space volume. A region may change shape during the evolution,
but its volume remains constant.

### Symplecticity

Let \(A\) be the Jacobian of the map from the initial state to the state
at time \(t\). Its entries are the partial derivatives of the final
coordinates with respect to the initial coordinates. In two dimensions,
\(|\det A|\) gives the local area scaling factor. For example, doubling
\(x\) and halving \(p\) preserves area. Doubling both coordinates
multiplies the area by four.

Hamiltonian dynamics satisfy a stronger condition called
**symplecticity**. For a system with \(d\) position coordinates and
\(d\) momenta, the Jacobian satisfies

\[
A^\top J A = J,
\quad J = \begin{pmatrix}0&I\\-I&0\end{pmatrix}.
\]

Here \(I\) is the \(d\)-dimensional identity matrix. For one position
and one momentum, this condition reduces to \(\det A=1\). In higher
dimensions, a map can preserve volume without being symplectic.

## Energy drift in forward Euler

For learned energy functions, Hamilton's equations rarely have a known
analytic solution. A numerical integrator approximates the state at
successive time intervals. The harmonic oscillator provides a direct
test of whether the numerical method preserves energy and area.

Let \((x_k,p_k)\) denote the numerical state after \(k\) steps of size
\(\epsilon\). The forward Euler method evaluates both derivatives at
the beginning of each step.

\[
\begin{aligned}
x_{k+1} &= x_k+\epsilon p_k,\\
p_{k+1} &= p_k-\epsilon x_k.
\end{aligned}
\]

Writing \(H_k=H(x_k,p_k)\) and expanding the squares gives

\[
\begin{aligned}
2H_{k+1} &= x_{k+1}^2+p_{k+1}^2\\
         &= (1+\epsilon^2)(x_k^2+p_k^2).
\end{aligned}
\]

Each step multiplies the energy by \(1+\epsilon^2\). With \(\epsilon=0.1\),
the energy increases by 1% per step. After 100 steps, the energy is
\(1.01^{100}\approx 2.70\) times its initial value.

The determinant of the Jacobian gives the same factor for the change
in phase-space area.

\[
\det\begin{pmatrix}1&\epsilon\\-\epsilon&1\end{pmatrix}
=1+\epsilon^2.
\]

Reducing the step size improves accuracy over a fixed time interval.
For any fixed \(\epsilon>0\) and nonzero initial state, however, the
energy increases without bound as the number of steps increases.

## The leapfrog integrator

For a separable Hamiltonian \(H(x,p)=E(x)+K(p)\), we can integrate
the dynamics of each term exactly. With \(E\) alone, position remains
constant and momentum changes at a constant rate. With \(K\) alone,
momentum remains constant and position changes at a constant rate.

In \(d\) dimensions, let \(M\) be a fixed symmetric positive definite
mass matrix. The kinetic energy is \(K(p)=\tfrac12 p^\top M^{-1}p\),
so the velocity is \(\nabla_p K(p)=M^{-1}p\). Choosing \(M=I\)
corresponds to unit mass in each coordinate.

Leapfrog combines a half step in momentum, a full step in position
and a second half step in momentum.

\[
\begin{aligned}
p_{k+\frac12} &= p_k-\tfrac{\epsilon}{2}\nabla_x E(x_k),\\
x_{k+1} &= x_k+\epsilon M^{-1}p_{k+\frac12},\\
p_{k+1} &= p_{k+\frac12}-\tfrac{\epsilon}{2}\nabla_x E(x_{k+1}).
\end{aligned}
\]

Each substep is an exact Hamiltonian flow, so their composition is
symplectic. The symmetric order also makes the method reversible.
Applying the same updates with step size \(-\epsilon\) recovers the
initial state in exact arithmetic. HMC uses both volume preservation
and reversibility in its acceptance test.

### Leapfrog applied to the harmonic oscillator

For the unit harmonic oscillator, define \(a=1-\epsilon^2/2\) and
\(b=1-\epsilon^2/4\). Substituting the first momentum update into
the other two equations gives

\[
\begin{aligned}
x_{k+1} &= ax_k+\epsilon p_k,\\
p_{k+1} &= -\epsilon b x_k+ap_k.
\end{aligned}
\]

The coefficient of \(x_k\) in the momentum update is
\(-\epsilon b=-\epsilon+\epsilon^3/4\). Omitting the cubic term would
give a determinant of \(1+\epsilon^4/4\). For the complete update, the
Jacobian satisfies

\[
\det A = a^2+\epsilon^2 b = 1.
\]

### Modified Hamiltonian and stability

For this oscillator, direct substitution shows that leapfrog exactly
preserves the quadratic form

\[
\widetilde H(x,p)
= \tfrac12(p^2+bx^2).
\]

For \(0<\epsilon<2\), \(b>0\) and the level sets of \(\widetilde H\)
are ellipses. The numerical trajectory remains on a single ellipse,
so the original energy \(H\) can vary but remains bounded.
At \(\epsilon=2\), \(b=0\). The update remains symplectic but is
unstable. For example, with \(p_0\ne 0\), the magnitude of the position
eventually increases linearly with the number of steps.

<figure class="article-figure">
  <img src="../../assets/images/blog/hamiltonian/numerical_err.png" alt="Four phase portraits comparing forward Euler, modified Euler and leapfrog at step sizes 0.3 and 1.2 against the exact circular orbit." width="2800" height="2800" loading="lazy">
  <figcaption><strong>Figure 3.</strong> Numerical solutions of the harmonic oscillator with initial state (1, 0) over the interval 0 ≤ <i>t</i> ≤ 6. Colour indicates the Euclidean distance from the exact state at each time. All panels use the same nonlinear colour scale.</figcaption>
</figure>

In Figure 3(a), the radius of the forward Euler trajectory increases
at each step. In Figure 3(c), the leapfrog trajectory remains close
to the exact circle. Even with bounded energy error, however, leapfrog
accumulates **phase error**, a difference between the numerical and
exact angles of rotation.

For \(0<\epsilon<2\), rescaling position to \(\tilde x=\sqrt b\,x\)
transforms the ellipse into a circle. In the \((\tilde x,p)\) plane,
one leapfrog step is a clockwise rotation through an angle \(\phi\)
satisfying

\[
\cos\phi=a,\qquad \sin\phi=\epsilon\sqrt b.
\]

The exact oscillator advances by \(\epsilon\) radians per step.
Leapfrog advances by \(\phi=2\arcsin(\epsilon/2)\). After \(L\) steps,
the difference in accumulated phase is \(L(\phi-\epsilon)\).

## Hamiltonian dynamics for sampling

Let \(\pi(x)\) denote the **target density**, the probability density
from which we want to sample. An energy-based model specifies this
density up to a normalising constant.

\[
\pi(x)\propto e^{-E(x)}.
\]

For example, \(E(x)=x^2/2\) gives a standard Gaussian distribution.
Minimising this energy gives \(x=0\). Repeating that value produces
the correct mean of zero and a variance of zero. The target variance
is one.

To apply Hamilton's equations, we introduce an auxiliary momentum
\(p\sim\mathcal N(0,M)\), independent of \(x\). This Gaussian has mean
zero and covariance \(M\). Its density is proportional to \(e^{-K(p)}\)
for the quadratic kinetic energy defined above. The joint density is

\[
\begin{aligned}
\pi(x,p)&\propto e^{-E(x)}e^{-K(p)}\\
        &=e^{-H(x,p)}.
\end{aligned}
\]

Integrating over \(p\) recovers the target density \(\pi(x)\) for any
positive definite mass matrix \(M\). This allows us to adjust the
velocity in different directions without changing the target. For a
quadratic kinetic energy, positive definiteness ensures that the
momentum density has a finite normalising constant.

<figure class="article-figure">
  <img src="../../assets/images/blog/hamiltonian/quadratics.png" alt="Graphs of positive definite, negative definite and indefinite quadratic forms in two momentum coordinates." width="3200" height="1600" loading="lazy">
  <figcaption><strong>Figure 4.</strong> Of the three quadratic forms, only the positive definite form in (a) defines a normalisable momentum density proportional to exp(−<i>Q</i>(<i>p</i>)). Each surface uses its own colour scale.</figcaption>
</figure>

Energy conservation keeps \(e^{-H}\) constant along each exact
trajectory. Volume preservation ensures that a region of initial states
retains its volume under the dynamics. Together these properties imply
that the joint density is **invariant**. If the initial states have
density \(\pi(x,p)\), the states at any fixed later time have the same
density.

Each exact trajectory is confined to one energy level. Resampling
the momentum between trajectories allows transitions between energy
levels while preserving the joint distribution.

## Hamiltonian Monte Carlo

HMC simulates a trajectory from the current position. The position
at the endpoint is a candidate for the next sample, called a **proposal**.
After accepting or rejecting the proposal, HMC repeats the procedure
with an independently sampled momentum. The resulting sequence of
positions is a **Markov chain**. Given the current position, the next
position is independent of the earlier positions.

Leapfrog preserves volume but introduces numerical error in the energy.
HMC uses a **Metropolis acceptance test** to correct for this error.
Starting from the current position \(x_0\), one iteration consists of
four steps.

1. Draw an independent momentum \(p_0\sim\mathcal N(0,M)\).
2. Take \(L\) leapfrog steps of size \(\epsilon\) to obtain \((x_L,p_L)\).
3. Compute the energy difference \(\Delta H=H(x_L,p_L)-H(x_0,p_0)\).
4. Accept \(x_L\) with probability \(\min(1,e^{-\Delta H})\). Otherwise retain \(x_0\).

If \(\Delta H\leq 0\), the acceptance probability is one. If
\(\Delta H=1\), it is \(e^{-1}\approx 0.37\). The **acceptance rate**
is the fraction of proposals accepted over a sequence of iterations.

### The Metropolis acceptance probability

Consider the momentum reversal \(p_L\mapsto -p_L\) at the endpoint.
Applying \(L\) leapfrog steps from \((x_L,-p_L)\) with the same step
size gives \((x_0,-p_0)\). A second momentum reversal recovers the
initial state. Reversing momentum leaves the kinetic energy unchanged,
and HMC discards the momentum after the acceptance test.

The proposal including momentum reversal is its own inverse and
preserves volume. The Metropolis ratio therefore reduces to the ratio
of the joint densities at the final and initial states. The normalising
constant cancels, giving \(e^{-\Delta H}\).

For the harmonic oscillator, the energy error can be expressed in terms
of position alone. Leapfrog preserves \(\widetilde H\), and
\(H-\widetilde H=\epsilon^2 x^2/8\). Evaluating this difference at
the two endpoints gives

\[
\Delta H = \tfrac{\epsilon^2}{8}(x_L^2-x_0^2).
\]

Both \(x_L=x_0\) and \(x_L=-x_0\) give zero energy error. HMC accepts
either proposal with probability one.

### Integration time and sample dependence

For the standard Gaussian target with unit mass, the Hamiltonian is
that of the harmonic oscillator. Exact integration conserves energy,
so every proposal is accepted. The dependence between successive
samples still varies with integration time.

At each iteration, draw \(p_0\sim\mathcal N(0,1)\) independently and
integrate for time \(\tau\). The exact solution gives

\[
x_\tau=x_0\cos\tau+p_0\sin\tau.
\]

The coefficient \(\cos\tau\) determines the dependence on the current
position. The coefficient \(\sin\tau\) determines the contribution of
the sampled momentum.

| Integration time | Next position | Result |
| --- | --- | --- |
| Quarter period | \(p_0\) | Independent Gaussian samples |
| Half period | \(-x_0\) | Sign reversal |
| Full period | \(x_0\) | Unchanged position |

For a half period and \(x_0=2\), the chain alternates between \(2\)
and \(-2\). After any even number of iterations, the sample mean
equals the target mean of zero. The empirical second moment, the
average of the squared samples, is always \(4\). The target second
moment is \(1\).

Leapfrog can produce the same behaviour. For \(\epsilon=1\), the
rotation angle in the rescaled coordinates is \(\phi=\pi/3\).
Three steps give \((-x_0,-p_0)\) and six steps recover \((x_0,p_0)\).
Both proposals have zero energy error. With six steps, the position
remains unchanged at every iteration, independently of the sampled
momentum.

The step size \(\epsilon\) controls the discretisation error and
\(L\epsilon\) is the integration time. To compare step sizes at fixed
integration time, halve \(\epsilon\) and double \(L\). To study the
effect of integration time on sample dependence, vary \(L\) at fixed
\(\epsilon\).

## Sampling from learned energies

For a trained [energy-based model](../../concepts/index.md#energy-based-formulation)
with parameters \(\theta\), the target density is
\(\pi_\theta(x)\propto e^{-E_\theta(x)}\). The force is
\(-\nabla_x E_\theta(x)\). The normalising constant is independent
of \(x\), so its logarithm has zero gradient with respect to \(x\).
It also cancels in the acceptance ratio.

In TorchEBM, the energy model returns one scalar per sample. Given a
batch of initial positions `x0`, the sampler differentiates the energy
with respect to each input while keeping the model parameters fixed.

```python title="sample.py"
from torchebm.samplers import HamiltonianMonteCarlo

model.eval()
sampler = HamiltonianMonteCarlo(step_size=0.01, n_leapfrog_steps=10)
chains = sampler(model, x0, n_steps=100, return_trajectory=True)
```

Each row of `x0` initialises a chain. Here `chains[:, -1]` contains the final
positions after 100 proposals per chain, each with 10 leapfrog steps.
The step size depends on the scale and curvature of the learned energy.

To assess sampling, initialise chains in different regions of the
distribution and compare statistics across chains. Two distinct modes
can have nearly identical energies. If the modes differ in the sign
of one coordinate, for example, compare the fraction of positive
values of that coordinate in each chain.

The [TorchEBM example](../../examples/10-sampling/01-mcmc/02-hamiltonian-monte-carlo.md)
compares 2, 10 and 50 leapfrog steps on a two-dimensional Gaussian.
It measures the correlation between successive samples of one coordinate
(lag-one autocorrelation) and checks whether the sample covariance
between the two coordinates is close to the known value of \(0.95\).

In the half-period example, the acceptance rate was 100% and the
sample mean agreed with the target mean. The empirical second moment
was four times the target value. For a learned distribution, a useful
diagnostic is a statistic that distinguishes the modes of interest.

## References

- Radford M. Neal, [MCMC Using Hamiltonian Dynamics](https://arxiv.org/abs/1206.1901). Sections 2 and 3 cover the integrator and the sampling algorithm.
- Michael Betancourt, [A Conceptual Introduction to Hamiltonian Monte Carlo](https://arxiv.org/abs/1701.02434). The geometry of the typical set and the role of momentum.
- [Stan Reference Manual](https://mc-stan.org/docs/reference-manual/mcmc.html). Step size, integration time and mass matrix adaptation.
