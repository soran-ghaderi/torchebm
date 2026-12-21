# Examples

Train a generative model and draw new samples from noise. Each example is a
runnable Python script.

- **[Flow matching](20-training/06-flow-matching/01-flow-matching-2d/)** learns to generate two curved bands from a cloud of noise. Start here.
- **[Denoising score matching](20-training/02-score-matching/01-denoising-score-matching/)** learns from noisy training data and samples with Langevin dynamics.
- **[MeanFlow](20-training/07-flow-maps/02-meanflow-2d/)** compares generation in one, two and four steps.
- **[Drifting models](20-training/08-one-step-generators/01-drifting-2d/)** train a network to generate a checkerboard in a single call.

## Browse by topic

| Topic | What you can do |
| --- | --- |
| [Training](20-training/index.md) | Train flows, diffusion-style score models, neural EBMs and one-step generators. |
| [Foundations](00-foundations/index.md) | Prepare datasets, choose interpolation paths and schedule parameters. |
| [Sampling](10-sampling/index.md) | Check MCMC and flow samplers against known targets. |
| [Sampling demos](90-showcase/index.md) | Visualize how particles move and where numerical error builds up. |

The first three sections run with `pip install torchebm`. The sampling demos
use extra plotting packages listed on each page.

## Folder layout

```
<slug>/
  main.py     the example: torchebm and the standard library only
  meta.yaml   title / summary / order / difficulty / tags / ci
  index.md    OPTIONAL: prose shown above the code on the website
  plot.py     OPTIONAL: renders figures locally (needs matplotlib)
```

Outside the sampling demos, `main.py` imports only `torchebm` and the standard
library, so it runs on a bare install. It is a linear script: a few constants at the top, then a body
that ends by printing the result (a shape, a metric, a recovered statistic),
with no `argparse`, `main()` function or device flags.

**Smoke mode.** Outside the sampling demos, `main.py` honours `TORCHEBM_SMOKE=1` by shrinking its
iteration counts so CI can execute it in seconds:

```python
SMOKE = os.getenv("TORCHEBM_SMOKE") == "1"
N_STEPS = 20 if SMOKE else 500
```

**Visualization is separate.** Pages show prose and code only. Where a figure
helps, the folder has a `plot.py` that writes into a local, gitignored
`assets/` folder.

## `meta.yaml`

The single source of an example's metadata, and the discovery signal: a folder
with a `meta.yaml` *is* an example.

```yaml
title: "Langevin Dynamics"
summary: "Sample a correlated 2D Gaussian with Langevin dynamics and recover its mean and covariance from 2000 chains."
order: 400
difficulty: intro
tags: [langevin, sampling, mcmc, 2d-energy]
entrypoint: main.py
ci:
  timeout: 120
```

`order` sorts examples within each section. The bands are 0-399 Foundations,
400-799 Sampling, 800-1199 Training, 1200+ Sampling Demos. `difficulty` is `intro`,
`intermediate` or `advanced`, shown as a colored badge in the tables and on
the page. The `ci` block is optional: `timeout` is in
seconds (default 120), and `skip: true` excludes a sampling demo from the
smoke run.

## Adding an example

1. Create a folder under the right tier, with a numeric prefix.
2. Write `main.py`: pure torchebm, prints its result, honours `TORCHEBM_SMOKE`.
3. Add `meta.yaml`, choosing an `order` inside the tier's band.
4. Optionally add `index.md` (prose) and `plot.py` (figures).
5. Verify:
   ```bash
   TORCHEBM_SMOKE=1 python examples/<tier>/<section>/<slug>/main.py
   pytest -m examples tests/examples
   mkdocs serve
   ```

The nav entry, the tables on the tier and section pages, and the page itself
are all generated from the folder.

## Tags

- capability: `langevin`, `hmc`, `score-matching`, `cd`, `eqm`, `energy-matching`, `flow`, `coupling`
- surface: `2d-energy`, `image`, `interpolant`, `integrator`, `scheduler`, `dataset`
- trait: `gpu`, `animation`, `comparison`, `showcase`
