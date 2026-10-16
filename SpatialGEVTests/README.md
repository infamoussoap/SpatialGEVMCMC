# SpatialGEV versus JAXSpatialGEV validation

Ten synthetic datasets use a **25 x 25 mesh**, 100 distinct randomly chosen
vertex stations, and 30 GEV observations per station. Seeds are 28--37.
Each dataset draws new station locations, Matérn fields, and observations.
The domain, generating parameters, priors, probe settings, and acceptance
tolerances are specified in `config.json`.

All ten convention-aligned comparisons passed. The largest fitted-coordinate
error was `1.87e-7`; the largest relative joint station/marginal covariance
error was `1.35e-6`. Unmodified SpatialGEV did not meet the equality
thresholds: its largest station SD difference was 2.06%, and its largest
station-mode difference was 0.0753 JAX posterior SD. Historical median fit
times were 3.78 s for JAX, 30.89 s for aligned R, and 37.91 s for native R.
These times include covariance calculations and are machine dependent.

## Verify the saved evidence without fitting

Install the root `requirements-reproduction.txt`, then run from the bundle:

```sh
python SpatialGEVTests/verify_results.py
python -m unittest discover -s SpatialGEVTests -p test_saved_results.py -v
```

These commands use NumPy and SciPy; they do not import JAX, execute R, or fit
models. The verifier checks hashes, input layout, independent station sets,
source identity, ordering, convergence, positive covariance matrices, CSV
tables, and all numerical thresholds. Errors are recomputed from raw means,
covariances, probe values, gradients, modes, and sparse Hessians. It checks
the recorded flags and summary against that evidence. The unit tests also
reject corrupted means, covariances, gradients, tolerances, convergence,
station indices, missing evidence, changed hashes, and escaping file paths.

To rebuild the report from verified numerical evidence:

```sh
python SpatialGEVTests/verify_results.py \
    --summary-dir SpatialGEVTests/results/verified_summary
```

Frozen results live at `reference_results/SpatialGEVTests/25x25`. Their
`artifact_manifest.json` binds every evidence file to the protocol and the
bundled Python source hashes. Fresh results are separate and ignored by Git.

## Run fresh comparisons

The optional R comparison needs R, TMB, Matrix, RcppEigen, jsonlite, and an
R C++ compiler. The tested R/package environment is in `R_environment.json`;
Python versions are pinned in the root reproduction requirements. The
installer downloads missing R dependencies into the ignored local `rlib/`.
It uses available package versions, rather than promising identical binaries
across R versions and platforms. INLA and the full SpatialGEV R package are
not needed: both models receive the exact supplied FEM matrices.

```sh
Rscript --vanilla SpatialGEVTests/install_dependencies.R

# One dataset, with new Python and R fits:
python SpatialGEVTests/run_batch.py --seeds 28
python SpatialGEVTests/verify_results.py \
    --root SpatialGEVTests/results --seeds 28

# All ten datasets; resume verifies existing cases before reusing them:
python SpatialGEVTests/run_batch.py --resume
python SpatialGEVTests/verify_results.py --root SpatialGEVTests/results
```

Runners and verifiers resolve their inputs relative to this bundle, so their
absolute script paths also work from another working directory. The Python
runner selects `Experiments/vendor` and records the imported source paths
relative to the bundle plus their hashes. R uses `--vanilla`, the local
upstream headers, and fresh cached compilation in `SpatialGEVTests/build`.
No development-workspace source, installed Python project package, original
data download, or reference posterior array is needed for a fresh fit.

## What the comparisons establish

`native.cpp` compiles the unchanged upstream `model_ab_spde.hpp`.
`aligned.cpp` reuses upstream likelihood, field-density, and prior helpers
with a test-only adapter. Upstream uses `sigma/v` as the Gaussian scaling,
where `v = 1/(4*pi*kappa^2)`; JAX uses continuum SD `tau/sqrt(v)`. The
adapter passes `sigma = tau*sqrt(v)` while retaining the PC prior on `tau`.
JAX uses `xi = 0.5*tanh(zeta)` and `zeta ~ Normal(0, 0.65)`; the native
comparison uses unconstrained `xi ~ Normal(0, 0.325)`. The adapter uses
JAX's exact link and prior. The upstream license, version, original source
paths, and hashes are retained under `vendor/SpatialGEV/`.

Checks cover three nonoptimal probe settings, all 1,250 fitted field
coefficients and five marginal coordinates, marginal covariance, and the
205 x 205 joint covariance of station predictors and marginal coordinates.
R fits require positive curvature and maximum marginal gradient below
`1e-6`. The JAX fit retains its native stationarity and two-step curvature
checks. No Hessian eigenvalues are clipped.

Reference `jax.json`, `reference.json`, data, matrices, CSVs, and comparison
reports preserve the completed runs. Raw JAX probe archives were added
afterward by reevaluating the saved probe settings, initialized at the
saved conditional modes; no outer marginal refit was performed. Original
fit reports and timings remain intact. `capture_probes.py` can perform this
supplementation on writable historical results; new fits save probes
automatically. The evidence manifest covers these additional archives too.

This is numerical implementation validation for matched Laplace--MQ model
conventions. FEM assembly is shared, stations are at vertices, and the
comparison does not establish exact-posterior accuracy or off-vertex
interpolation accuracy. Native mismatches are reported separately and do
not turn a passing aligned numerical check into a failing test.
