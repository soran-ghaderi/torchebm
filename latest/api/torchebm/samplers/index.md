# `torchebm.samplers`

Sampling algorithms for energy-based models and generative models.

Includes: - MCMC samplers (Langevin dynamics, HMC) for energy-based models - Gradient-based optimization samplers for energy minimization - Flow/diffusion samplers for trained generative models

Modules:

| Name | Description |
| --- | --- |
| `flow` | Flow-based sampler for trained generative models. |
| `flow_map` | Flow-map sampler for one-step and few-step generation. |
| `gradient_descent` | Gradient-based optimization samplers. |
| `hmc` | Hamiltonian Monte Carlo Sampler Module and Riemannian Manifold Hamiltonian Monte Carlo sampler. |
| `langevin_dynamics` | Langevin Dynamics Sampler Module. |
| `mixed_field` | Mixed-field sampler: transport to a threshold, then refinement. |
