# Higher-resolution Canadian experiment

The supplied mesh has 3,951 vertices and 7,584 triangles in EPSG:3347
kilometers. The original Canadian mesh has 1,932 vertices. The finer mesh
retains the original boundary, stations, ordering, and observations.

## Run

From the repository root, after installing `requirements-reproduction.txt`:

```sh
python higher_resolution_canada_mesh/mcmc/run.py --check-inputs
python higher_resolution_canada_mesh/Canada_SpatialGEV/run.py --check-inputs
python higher_resolution_canada_mesh/mcmc/run.py
python higher_resolution_canada_mesh/Canada_SpatialGEV/run.py
python higher_resolution_canada_mesh/plot_posterior_comparison.py
python higher_resolution_canada_mesh/funnel_diagnostics/run.py
```

These paths also work when invoked as absolute script paths from another
working directory. The data path in `mcmc/configuration.json` is relative
to the repository root. Runners resolve it from their own location.

Five MCMC chains use seed 2026101403. Both blocks use eight integration
steps and a 90-degree maximum total rotation, with shared adaptive angles.
Burn-in consists of four 1,000-iteration reference windows, 500 final
angle-tuning iterations, and 500 fixed settling iterations. References
freeze after iteration 4,000 and angles after 4,500.

At 5,000 retained draws per chain, every sampler coordinate, natural
hyperparameter, shape, log posterior, and both physical mesh fields are
screened for rank R-hat below 1.01 and bulk/tail ESS at least 400.
If needed, sampling continues without readaptation in 1,000-draw segments,
up to 10,000 per chain. Constant, stuck, and nonfinite coordinates fail.
The saved reference run first passed at 9,000 draws per chain. These
screens do not prove convergence or validate the statistical model.

The separate Laplace--MQ fit uses the same model and 25,000 Gaussian draws
with seed 2026103132. It checks parity against the new MCMC input audit;
run MCMC first for a full reproduction. Its input-only check can run
before MCMC. Comparison figures read the resulting physical mesh fields.
Funnel ranking uses MCMC log-scale quartiles for both methods and includes
all retained draws; the retained count is read from the new result.

`source_snapshot/` directories contain runtime packages and helpers loaded
by these runners. Keep them when moving the experiment. Numerical package
sources are unchanged from the completed runs. Portable wrappers and
helpers are documented in `../provenance/CURATION.md`.

Optional `launch.py` wrappers produce timestamped logs, propagate failure
exit codes, and prevent sleep with `caffeinate` when available. Direct
`run.py` commands are sufficient. Incomplete sampling segments require
checkpoint inspection rather than deletion or silent overwrite. Use a
fresh clone for an independent rerun.

## Mesh construction

The included mesh is the exact input used by the completed study; there is
no need to rebuild it. To reconstruct it deliberately, run:

```sh
python higher_resolution_canada_mesh/build_mesh.py
```

This overwrites the supplied mesh/FEM/geometry outputs and construction
manifest. It reads the original mesh and observations under
`Experiments/finalized_meshes/Canada/`, uses lattice spacing
`110 / sqrt(2)` km, retains boundary corners, subdivides boundary segments,
and checks topology, FEM solves, interpolation, and coverage. Different
Qhull or numerical-library versions may affect triangulation. Rebuilding
may invalidate the published bundle hashes; use a separate clone.

`mcmc/configuration.json` is the authoritative sampling configuration.
The old mesh-demo `mcmc_config.json`, whose settings differ from the
completed experiment, is intentionally excluded. All original-result
summaries are isolated under `../reference_results/`.
