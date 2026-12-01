# Bayesian Inference for Spatial Extremes: Efficient Sampling and Laplace Correction

Replication bundle for James Chok's paper on fitting Bayesian spatial
generalized extreme-value (GEV) models and estimating how local extremes vary
across regions. The repo includes fixed finite-element meshes, annual station
observations, model configurations, and the published figures and tables.
[Read the paper on arXiv](https://arxiv.org/abs/2611.40183v1)

## Methods and experiments

The model gives the GEV location and log scale spatial fields on a triangular
mesh, with a common shape parameter. Within each application, all methods
use the same observations, mesh, and posterior target.

| Method | Role in the comparison |
| --- | --- |
| LR-S-HMC | Laplace-reference split Hamiltonian Monte Carlo supplies the national posterior reference fits. |
| L-MQ | The joint Laplace mode–quadrature approximation combines conditional Gaussian field approximations with integration over hyperparameters. |
| L-MQ-TMC | A third-order Taylor mean correction shifts the Gaussian field means and preserves their covariance. It uses derivatives at the fitted mode and requires no MCMC draws. |
| L-MQ-VBC | A variational mean correction provides a second fixed-covariance approximation for comparison. |
| Stan NUTS | MAP-preconditioned No-U-Turn sampling provides a matched comparison with LR-S-HMC on the Edinburgh submesh. |

The regional analysis compares 23 area averages and eight within-country
contrasts in local 100-year return levels. It also estimates exceedance-area
curves that give the fraction of mapped land where the local return level
exceeds a given threshold.

### Datasets

The national comparison in the paper uses cohorts from 1996–2025. A station-year
needs valid observations covering at least 70% of the calendar year, and each
station needs at least ten accepted years. The Edinburgh comparison uses 277
UK stations and 5,493 annual maxima on a 100-vertex submesh.

| Application | Annual maximum of | Stations | Station-years | Mesh vertices |
| --- | --- | ---: | ---: | ---: |
| UK rainfall | Daily rainfall (mm) | 3,177 | 64,190 | 1,337 |
| French temperature | Daily maximum shelter temperature (°C) | 2,550 | 57,493 | 2,500 |
| Canadian snowfall | Available monthly snowfall totals (cm) | 819 | 13,954 | 3,951 |

[Data sources and conditions](DATA_SOURCES.md) ·
[Rebuild the annual observation tables](paper/data/README.md) ·
[View the meshes](paper/reference/figures/meshes.pdf)

### Selected results

- **National fitting costs.** Five-chain LR-S-HMC took 13.23 minutes for the UK,
  41.92 minutes for France, and 222.15 minutes for Canada. The runs retained
  5,000, 5,000, and 13,000 draws per chain respectively. The TMC calculation took
  about 0.5 seconds per application from the fitted L-MQ quantities. That
  incremental time excludes joint draw generation and posterior assessment.
  [Fitting times and diagnostics](paper/reference/tables/cost.tex)
- **Regional accuracy.** Across 23 mapped-land averages of local 100-year
  return levels, TMC reduced the largest empirical CDF discrepancy from 0.633
  to 0.031. In Nouvelle-Aquitaine, the fraction of reference draws above the
  approximate 95% interval dropped from 44.6% to 2.8%. L-MQ and L-MQ-TMC
  still underestimated location uncertainty at some Canadian stations.
  [Regional CDFs](paper/reference/figures/area_regional_cdfs.pdf) ·
  [Interval tails](paper/reference/tables/areal-tails.tex) ·
  [Station accuracy](paper/reference/tables/station-accuracy.tex)
- **Edinburgh sampler comparison.** With four chains and 5,000 retained draws
  per chain, LR-S-HMC took 75.29 seconds and Stan NUTS took 1,775.82 seconds in
  the reported run. None of the 3,347 posterior comparisons was significant
  after Holm adjustment. The final NUTS fit recorded 39 divergences.
  [Timings and diagnostics](paper/reference/tables/nuts-cost.tex) ·
  [Posterior comparisons](paper/reference/edinburgh/agreement.csv)

## Quick verification

Use Python 3.12 on macOS or Linux, or in WSL on Windows. From a fresh checkout,
create an environment and run the checks.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r paper/requirements.txt
bash paper/reproduce.sh check
```

This checks the distributed inputs, station interpolation, cohort sizes, and
selected results against the archived summaries. It also runs the Python
tests. Full fits take several hours and require tens of gigabytes for saved
draws and regional geometry. The reported times reflect the paper's hardware
and run configuration.

## Run and inspect the analyses

Run these commands from `paper/` after installing the dependencies for each
workflow. The full guide lists system dependencies, output locations, and
ways to resume long runs. [Reproduction guide](paper/README.md)

| Workflow | Command |
| --- | --- |
| Fit one national case | `bash reproduce.sh national --countries France` |
| Fit all three national cases | `bash reproduce.sh national` |
| Generate national figures and tables after fitting | `bash reproduce.sh national-assets` |
| Plot national GEV location and scale after preparing the regional boundaries | `bash reproduce.sh parameter-maps` ([Appendix A maps and prerequisites](paper/README.md#appendix-a-parameter-maps)) |
| Run the local Stan comparison and tuning pilots | `bash reproduce.sh edinburgh` |
| Run mapped-land averages, paired contrasts, and exceedance-area analyses after the national fits | `bash reproduce.sh regional all` |
| Recheck the French variational correction after the regional analyses | `bash reproduce.sh paca` |
| Run synthetic validation against the aligned R/TMB implementation | `bash reproduce.sh synthetic` |

The UK and Canada workflows also cover funnel diagnostics, mesh-resolution
comparisons, and station uncertainty.
[UK and Canada fitting and diagnostics](UK_CANADA_WORKFLOWS.md)

[Data and model configurations](paper/README.md) · [Inference code](paper/package) · [Published figures](paper/reference/figures) ·
[Published tables](paper/reference/tables)

## Citation

```bibtex
@misc{chok2026bayesian,
  author = {James Chok},
  title = {Bayesian Inference for Spatial Extremes: Efficient Sampling and Laplace Correction},
  year = {2026},
  eprint = {2611.40183},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.40183v1}
}
```
