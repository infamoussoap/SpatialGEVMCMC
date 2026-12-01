# SpatialGEVMCMC replication bundle

Code, finalized observations, and fixed meshes for spatial GEV inference
with median-reference LR-SOL ASIS MCMC and the sparse Laplace--MQ
approximation. Both UK rainfall and Canadian snowfall experiments are
included, along with the higher-resolution Canadian mesh experiment.

The numerical implementations are bundled locally. No installation from
the original development directory, R/INLA, or external data download is
needed to run the UK and Canada experiments. Optional synthetic validation
against the original SpatialGEV implementation additionally uses R/TMB.

## Install

Use Python 3.12 on macOS or Linux; on Windows, use WSL. The
higher-resolution runners use POSIX file locking. From this repository:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-reproduction.txt
```

`requirements-reproduction.txt` pins the scientific packages in the local
environment at bundle preparation. Python, NumPy, SciPy, and JAX versions
also match those recorded in the completed MCMC runs. Package transitive
dependencies and system BLAS are not fully locked. CPU float64 and two
numerical threads are configured by the runners. Numerical differences
across platforms, BLAS implementations, or JAX versions can change draws,
model fingerprints, and the diagnostic stopping iteration.

## Verify without fitting

```sh
python scripts/verify_bundle.py
python scripts/check_inputs.py
```

The first command checks file hashes, source syntax, and provenance of the
unchanged numerical packages and inputs using only the standard library.
The second runs all six input-check entry points in isolated processes,
checking observations, station ordering, mesh coverage, and model setup.
It constructs full modal bases but performs no optimization or sampling.
Input checks may take a minute. Both commands work from any directory.

## Validate JAXSpatialGEV against SpatialGEV

Ten saved synthetic comparisons use a 25 x 25 mesh, 100 randomly selected
vertex stations, and 30 observations per station. Verify their numerical
evidence without JAX, R, or refitting:

```sh
python SpatialGEVTests/verify_results.py
python -m unittest discover -s SpatialGEVTests -p test_saved_results.py -v
```

To run a fresh comparison, install the optional R dependencies and fit one
dataset. Writable output is separate from the frozen evidence:

```sh
Rscript --vanilla SpatialGEVTests/install_dependencies.R
python SpatialGEVTests/run_batch.py --seeds 28
```

All ten matched-convention checks passed in the reference runs. The original
unmodified R model retains different field-scaling and shape-prior
conventions; its station SDs differed by at most 2.06%. Protocol, thresholds,
all-ten reproduction commands, and scope are documented in
[SpatialGEVTests/README.md](SpatialGEVTests/README.md).

## Reproduce the original UK and Canada experiments

```sh
python Experiments/run_all.py
```

This fits Canada MCMC, UK MCMC, and both Laplace--MQ approximations, then
runs the comparison, return-level, funnel, uncertainty, and convergence
analyses. There is a five-minute cooldown before each original MCMC fit.
Use `--start-canada-now` to skip the first cooldown. The detailed protocol
and individual commands are in [Experiments/README.txt](Experiments/README.txt).

Each MCMC fit has five chains, 3,000 discarded burn-in iterations, and
5,000 retained draws per chain. Both sampler blocks use six integration
steps and at most 90 degrees total rotation. Each Laplace--MQ experiment
saves 25,000 joint Gaussian draws. Priors and seeds are explicit in
`Experiments/settings.json`.

| Dataset | Stations | Maxima | Mesh vertices per field | Response |
| --- | ---: | ---: | ---: | --- |
| UK | 4,941 | 66,027 | 1,337 | Annual maximum daily rainfall, mm |
| Canada | 2,498 | 25,563 | 1,932 | Annual maximum monthly snowfall, cm |

Completed results are reused. After fitting, regenerate analyses with:

```sh
python Experiments/analyze_all.py
```

## Reproduce higher-resolution Canada

This uses the same Canadian observations, priors, intercepts, and MCMC
seed on a 3,951-vertex mesh. Run these commands in order:

```sh
python higher_resolution_canada_mesh/mcmc/run.py
python higher_resolution_canada_mesh/Canada_SpatialGEV/run.py
python higher_resolution_canada_mesh/plot_posterior_comparison.py
python higher_resolution_canada_mesh/funnel_diagnostics/run.py
```

The MCMC protocol uses eight integration steps per block and 5,000
discarded burn-in iterations. Sampling starts with 5,000 retained draws
per chain and extends by 1,000 until every specified diagnostic passes or
10,000 draws per chain are reached. The saved reference run passed at
9,000 draws per chain. The comparator saves 25,000 Gaussian draws.
Funnel plots use the actual retained count of the new run.

The `launch.py` beside each higher-resolution runner is an optional
timestamped logging wrapper. It uses `caffeinate` when available on macOS
and otherwise launches Python directly. See the
[higher-resolution README](higher_resolution_canada_mesh/README.md).

Full inference takes hours and writes many GB of output. Allow roughly
30 GB of free disk space for both studies and their derived arrays, with
additional headroom for temporary files and checkpoints. The reference
runs were CPU runs on Apple Silicon; timing is machine dependent.

## Included files and saved reference results

- `Experiments/`: runnable original experiment code, frozen numerical
  packages, finalized CSV observations, and fitted meshes/station tables.
- `higher_resolution_canada_mesh/`: exact finer mesh, FEM arrays, runtime
  source snapshots, runners, and analysis code.
- `reference_results/`: completed-run CSV/JSON summaries, diagnostics,
  input/source hashes, and selected higher-resolution figures. These are
  separated from writable output locations so a clean clone fits afresh.
- `SpatialGEVTests/`: optional R/TMB cross-implementation tests, exact minimal
  upstream source/license, a fixed protocol, and saved-result verification.
  Its frozen reference evidence also includes small synthetic NPZ arrays
  and sparse Matrix Market files under `reference_results/SpatialGEVTests/`.
- `provenance/`: original-file hashes, environment records, and a list of
  curation changes. `bundle_manifest.json` checks the published contents.

Reference outputs are provided for comparison, not as substitutes for
posterior draws. Large posterior arrays, adaptation matrices, checkpoints,
sampling segments, return-level caches, logs, and machine-specific monitor
records are omitted and ignored by Git. No Git LFS setup is required.
Do not copy reference `summary.json` files into live run directories:
completion checks expect their associated posterior arrays to exist.

## Data, provenance, and scope

Read [DATA_SOURCES.md](DATA_SOURCES.md) before using or redistributing the
data, including the Canadian data terms. The CSV files and fitted mesh
inputs retain their original bytes. UK station order is fixed by
`src_id`; Canadian order by `fixed_station_id`. The Canadian input audit
records two excluded station histories; zero maxima were removed before
the finalized CSV was created.

Replication starts with the supplied finalized annual maxima. The original
raw monthly extraction and complete observation preprocessing pipeline
are not supplied. Mesh-generation evidence is included; the exact fitted
meshes are the authoritative inputs. Archived drafts, cancelled validation
fits, and the full original third-party R SpatialGEV source tree are excluded.
Two original headers and their license are included for the optional
synthetic implementation validation. This repository does not rebuild the
manuscript or its auxiliary validation appendices.

The model uses location and log-scale Matérn SPDE fields on fixed P1 FEM
meshes, retaining every modal coefficient, with a common transformed GEV
shape and PC hyperpriors. The bundled JAX comparator implements the
Laplace--MQ construction; it is separate from the original R package.
R-hat and ESS thresholds are diagnostic screens, not proof of convergence.
Interval content describes the specified posterior, not frequentist
coverage. Exact repetition of wall times or bitwise draws is not promised.

No new software license is assigned by this curation. The included upstream
SpatialGEV files retain their GPL-3 license and attribution. Data retain
their source terms; publishing these files does not relicense third-party data.
