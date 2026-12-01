# Edinburgh sampler comparison

Run the commands below from the repository's `paper/` directory after preparing
the national UK inputs. The workflow extracts whole triangles around Edinburgh
from the fixed UK mesh and reassembles natural boundary conditions on the local
domain. The published target has 100 vertices, 162 triangles, 277 stations and
5,493 annual rainfall maxima for 1996–2025. It inherits the UK pooled offsets,
spatial priors and shape prior. Both samplers target this same local posterior.

## Run

Use the paper's Python environment, R with a C++17 toolchain, LaTeX
(`latex` and `dvipng`), and Poppler (`pdftoppm`). The shell and lock handling
assume macOS or Linux. The installer uses a local R library and pins rstan
2.32.7 and StanHeaders 2.32.10, which provide the native Stan interfaces used
in this comparison. The four fits produce raw warmup and retained CSVs,
checkpoints and arrays. Allow several gigabytes of writable disk space.

```sh
Rscript nuts_comparison/install_dependencies.R
python results/scripts/run_edinburgh.py --run
```

The controller prepares both representations of the target, runs LR-S-HMC,
runs the primary Stan comparison, checks posterior densities and draws, runs
the three matched tuning fits, and builds the manuscript outputs. Repeating
the command reuses completed sampling stages. Status and primary-run logs
are in `results/Edinburgh/workflow/`. Lower-target runs have their own logs
and checkpoints under `nuts_comparison/pilots/`.

The UK preparation supplies `data/clean_data/UK/annual_maxima.csv` and
`mesh/UK/{mesh.npz,data.npz,stations.csv,station_matrix.npz,data_audit.json,design_geometry.geojson}`.
Local input preparation checks observation identity, station ordering, mesh
connectivity and barycentric interpolation against the national inputs.

## Protocol

LR-S-HMC uses four batched chains, 3,000 discarded iterations, the UK frozen
block settings after adaptation, and 5,000 initial retained draws per chain.
The UK stopping rule adds 1,000 draws if the rank or ESS screen fails. Four
parallel one-thread NUTS chains use seed 0, exactly 5,000 warmup and 5,000
retained iterations each, dense metric adaptation and a tree-depth limit of
10. All NUTS chains begin at the joint unconstrained MAP. Its inverse Hessian
initializes the dense inverse metric. The precision eigenvalue floor is
`1e-8` and affected zero eigenvalues in the published fit.

Target acceptance is 0.995 for the primary NUTS fit. The pilot fits use 0.8,
0.9 and 0.95 with the same inputs, settings, seed and validated MAP. The
native Stan sampler is checked against stock rstan and Stan's native service
and tested for exact continuation. Supported and unsupported posterior
probes independently compare Stan with JAX. Timing uses each job's elapsed
wall time on the same machine and, for NUTS's retained-phase time, the
slowest chain. Pilot runs have separate timers. Compilation, hardware and
numerical libraries can affect timings and sampled trajectories.

## Results

The paper tables and figure are under `paper_support/nuts_assets/`.

| Output | Contents |
| --- | --- |
| `tables/cost.tex`, `tables/efficiency.tex` | Whole-job and retained-phase timings, diagnostics and ESS rates |
| `tables/pilots.tex`, `tables/diagnostics.tex` | Matched target-acceptance runs and primary chain diagnostics |
| `tables/hyperparameters.tex` | Median, 2.5th and 97.5th percentiles for the five natural-scale hyperparameters |
| `agreement.csv`, `tables/sensitivity.tex` | All 3,347 primary differences, their combined MCSE and Holm adjustments, and sensitivity to 20/40/80 batches per chain |
| `hyper_quantile_summary.csv`, `hyper_quantile_batch_mcse.csv` | Hyperparameter quantile estimates and MCSEs |
| `figures/posterior_agreement.pdf` | Station posterior means and SDs with Monte Carlo error bars |
| `provenance.json` | Target identity, run configuration, checksums and checks on numerical outputs |

The manuscript inventory comprises five hyperparameters, three quantities at
each of 277 stations and two station-network summaries. Each station or network
quantity contributes its mean, SD and two credible endpoints. The five
hyperparameters contribute three quantiles apiece. The general-purpose
outputs under `nuts_comparison/comparison/` also include exploratory mesh
functionals and hyperparameter moments. The manuscript builder selects the
838 estimands, computes the hyperparameter quantiles directly from the saved
chains and reapplies Holm adjustment to the selected family. To regenerate
these outputs from completed runs, use:

```sh
python paper_support/scripts/build_nuts_assets.py
```

To repeat the separate warmup-length timing check in the text, run
`python -m nuts_comparison.run_acceptance_pilots --short-warmup` after the
primary fit. This uses the primary target, MAP, acceptance 0.995 and 5,000
retained draws with 3,000 warmup iterations. It writes a separate fit and
the measured difference in controller wall time to
`nuts_comparison/pilots/warmup_03000/timing_comparison.json`.
