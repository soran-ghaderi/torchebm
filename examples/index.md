# Examples

Every example is one folder whose `main.py` runs on a bare
`pip install torchebm`. CI smoke-runs every example outside the Showcase tier
on pushes and pull requests to `master`.

Each page in this section is generated from the `main.py` and `index.md` of
the folder it documents.

## Tiers

| Tier | Covers | Theory |
| --- | --- | --- |
| [Foundations](00-foundations/index.md) | energies, datasets, schedulers and interpolants | [Concepts](../concepts/index.md) |
| [Sampling](10-sampling/index.md) | sampling fixed, known targets | [Sampling](../concepts/sampling.md) |
| [Training](20-training/index.md) | training models on data | [Training](../concepts/training.md) |
| [Showcase](90-showcase/index.md) | longer scripts that write animations | [Concepts](../concepts/index.md) |

## Folder layout

```
<slug>/
  main.py     the example: torchebm and the standard library only
  meta.yaml   title / summary / order / difficulty / tags / ci
  index.md    OPTIONAL: prose shown above the code on the website
  plot.py     OPTIONAL: renders figures locally (needs matplotlib)
```

Outside the Showcase tier, `main.py` imports only `torchebm` and the standard
library, so it runs on a bare install. It is a linear script: a few constants at the top, then a body
that ends by printing the result (a shape, a metric, a recovered statistic),
with no `argparse`, `main()` function or device flags.

**Smoke mode.** Every `main.py` honours `TORCHEBM_SMOKE=1` by shrinking its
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

`order` places the example in the global learning path: 0-399 Foundations,
400-799 Sampling, 800-1199 Training, 1200+ Showcase. `difficulty` is `intro`,
`intermediate` or `advanced`, shown as a colored badge in the nav, the tables
and the page. The `ci` block is optional: `timeout` is in
seconds (default 120), and `skip: true` excludes a heavy showcase from the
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
