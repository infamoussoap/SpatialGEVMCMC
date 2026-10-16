Curated replication bundle
--------------------------
This file documents the original protocol. Saved reference outputs are
now under ../reference_results/Experiments, separate from new run output.
Install ../requirements-reproduction.txt and see ../README.md first.
The frozen numerical packages and fitted inputs are unchanged.

Spatial GEV experiments: median-reference ASIS MCMC and sparse Laplace
===================================================================

Execution status is recorded in status.json and the per-case run logs.

This is a self-contained experiment bundle. It contains the finalized data,
fixed meshes, station ordering, coastlines, and frozen copies of both
numerical packages under vendor/. It does not load files from any other
experiment or require the packages beside this folder. All paths resolve
relative to this folder, independent of the shell's working directory.
Move/copy the complete folder together if relocating the experiment.

Environment and launch
----------------------
Use Python 3.12 with the dependencies listed in requirements.txt. The
existing py312 scientific environment has the required libraries. For a
new environment, install requirements.txt before starting. No document
compiler, ReportLab, NumPyro, or network access is needed for these fits.

From the project directory, when ready to execute:

    python Experiments/run_all.py

From within this folder, use:

    python run_all.py

The manager fits Canada MCMC, UK MCMC, Canada SpatialGEV, UK SpatialGEV,
then runs every analysis and plot. It waits five minutes before each MCMC
fit. The UK cooldown starts after Canada MCMC and its diagnostics/plots
finish. SpatialGEV runs after both MCMC fits. Numerical thread limits are
two; JAX uses CPU float64. --start-canada-now explicitly skips only the
initial Canadian cooldown; the full quiet interval before UK is retained.

Useful alternatives:

    python run_all.py --fits-only
    python run_all.py --analyze-only
    python analyze_all.py

Completed fits are reused. Partial posteriors are preserved and cause an
error; inspect their checkpoints rather than silently overwriting them.
Analysis can be regenerated from this bundle's saved draws without fitting
the posterior again. --skip-prefix omits only the additional cumulative
ESS/R-hat screens, leaving the full-run diagnostics and other analyses.

Individual runs, from this folder:

    python UK_MCMC/run.py
    python Canada_MCMC/run.py
    python UK_SpatialGEV/run.py
    python Canada_SpatialGEV/run.py

Individual runners do not insert cooling intervals. MCMC runners accept
--analyze-only. All four runners accept --check-inputs; that checks local
inputs but does not sample.

Statistical specification
--------------------------
Annual block maxima have independent GEV likelihood terms conditional on
station parameters. Location mu and eta=log(sigma) are fixed intercepts plus
independent Matern SPDE fields, with nu=1, alpha=2, mass-lumped FEM, natural
boundary conditions, and every mesh mode retained. P1 barycentric
interpolation places stations within triangles; stations need not be mesh
vertices. There is no nugget. A single common shape is inferred as
xi=0.5*tanh(zeta), with zeta ~ Normal(0, 0.65^2).

The PC priors are on range rho and continuum field standard deviation tau.
All threshold probabilities are 0.5. UK: rho0=300 km for both fields,
tau0=15 mm for mu and 0.5 for eta; intercepts 32.958127 and 2.379545.
Canada: rho0=600 km, tau0=40 cm and 1.0; intercepts 33.917807 and 3.254220.
The bundled meshes/station lists fix the observation design. UK has 4,941
stations and 66,027 maxima; Canada has 2,498 stations and 25,563 maxima.
The Canadian CSV's two excluded station IDs are recorded in input audits.
The exact input choices, model units, priors, and seeds are in settings.json.

MCMC uses the lrsol_asis_gev median-reference blocked LR-SOL ASIS sampler:

  * Five chains; 3,000 discarded burn-in iterations; 5,000 retained draws
    per chain; 25,000 retained draws in total.
  * Both field/shape and centered hyperparameter blocks use six integration
    steps and at most 90 degrees total rotation, not 90 degrees per step.
    The maximum per-step rotation is therefore 15 degrees.
  * Field/shape references use pooled median log hyperparameters at burn-in
    iterations 1,000 and 2,000. The centered hyperparameter reference update
    is unchanged. Reference fitting does not move the live chains.
  * References freeze after iteration 2,000. Block angles adapt through
    2,500, followed by 500 fixed settling iterations. Target acceptance is
    0.8, angles are shared across chains, and angle jitter is zero.
  * Each fit constructs a fresh package-generated initial Laplace reference.
    It does not use the separate SpatialGEV approximation for initialization.

The generic package defaults in vendor/ are overridden explicitly by
settings.json for both MCMC blocks. The inference implementation is kept
intact. The two dataset seeds are 2026101401 and 2026101403.

SpatialGEV independently fits the sparse CPU Laplace/MQ approximation to
the same centered posterior, including hyperparameter uncertainty and the
linear sensitivity of the conditional field mean. It saves analytic field
and station moments plus 25,000 joint Gaussian draws per dataset. Seeds
are the respective MCMC seed plus 1729. Draws are not truncated or filtered;
observed-data GEV-support violations are reported. This is a separate
approximation, not an MCMC chain or a fixed-hyperparameter calculation.

Outputs
--------
UK_MCMC/, Canada_MCMC/
  Draws, checkpoints, frozen references, adaptation records, physical
  mu/log-sigma mesh draws, posterior means/SDs, station means, key parameter
  summaries, acceptance, timing, all-coordinate and field ESS/R-hat, trace
  plots, posterior maps, input audit, and executed local source snapshots.

UK_SpatialGEV/, Canada_SpatialGEV/
  Joint Gaussian draws, fitted approximation/precision/sensitivity, analytic
  mesh/station posterior means/SDs/95% intervals, natural hyperparameter
  moments, shape summary, optimizer history, support checks, timings, maps,
  input audit, and executed local source snapshots.

Root outputs
  comparison.csv, key_parameter_comparison.csv, timing.csv, results.json,
  summary.txt, diagnostics.png, status.json, and cooldown_audit.json.
  timing.csv includes all four fits. Numerical fit timings exclude cooling;
  execution_timing.json also records process time including diagnostics.

prefix_convergence/
  Retrospective ESS/R-hat screens at 1,000-draw increments, stopping at the
  first passing prefix per country. Full 5,000-draw diagnostics remain in
  the MCMC folders. This does not change the retained sampling length.

mcmc_vs_laplace/
  Mesh/station/hyperparameter comparison tables; 10-/100-year return levels;
  mean, uncertainty and record-length maps; selected station densities;
  conditional spread and joint field/hyperparameter plots; timing and
  diagnostic context. Both methods' inputs come only from the four folders
  above. Model/input hashes establish that the comparison uses one target.

mcmc_vs_laplace/followups/
  1. Common-MCMC-quartile funnel geometry at every station, country
     associations, cohorts, and spatial bootstrap uncertainty.
  2. Posterior content of Laplace intervals, upper-tail probabilities, and
     return-level endpoint errors, with five-chain/batch Monte Carlo error
     and independent Laplace endpoint uncertainty.
  3. Record-only and four-predictor L2 logistic screening models, five-fold
     spatial CV on 600 km tiles, 100 km buffers, grid/buffer sensitivities,
     PR curves, top-risk recall, heatmaps, and descriptive UK transfer.
  4. Station-weighted latitude regions, regional mean/max return-level
     distributions and tail content, and 3,000 distance-stratified station
     pairs per country with correlation errors and Monte Carlo uncertainty.
  Thirteen named scientific figures are generated in figures/. CSVs hold
  all numerical results. Derived station z100 caches occupy about 3 GB.

mcmc_vs_laplace/followups/station_funnels/
  The five strongest new MCMC funnels per country, with every paired draw
  counted on matched MCMC/Laplace hexagon grids. Saves ten comparisons and
  two country overviews in PNG/SVG, plus the exact counts per hexagon.

Interpretation and reproducibility
----------------------------------
Rank-normalized split R-hat < 1.01 and bulk/tail ESS >= 400 are diagnostic
screens, not proof of convergence. ESS/sec divides pooled-chain ESS by
five-chain sampling wall time including I/O, excluding burn-in and analysis.
Diagnostic failures are reported and must qualify posterior comparisons;
analysis does not assume the new sampler will pass or reproduce old counts.

Interval content is posterior content, not frequentist coverage. Regional
means are station weighted. Regional maxima are maxima of station return-
level parameters, not return levels of regional annual maxima. The control
station is selected from the newly computed agreement criteria; a documented
fallback is used if no three-observation station meets them. A one-class
classification training fold uses its constant class probability; it does
not fabricate a logistic coefficient or a meaningful AP with no positives.

No earlier posterior draws or comparisons are bundled. No LaTeX sources,
document compilers, report builders, or archived validation projects are
included. Source snapshots and input manifests describe only these runs.
PNG/SVG and the MCMC posterior-map PDFs are scientific plots, not reports.
The numerical analyses use all retained draws; independent per-chain
Monte Carlo errors are retained for the relevant posterior functionals.

Launching the commands above starts computation. Fit completion, diagnostics,
timings, and analysis completion are recorded as the pipeline executes.
