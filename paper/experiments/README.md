# Regional return-level experiments

From the paper reproduction directory, run

```sh
python -m pip install -r experiments/requirements-area.txt
python experiments/reproduce_area.py all --list
python experiments/reproduce_area.py all --threads 4
```

Install the national fitting environment first. Use Python 3.12 on Linux or
macOS and a LaTeX installation with `latex`, `dvipng`, and the Computer
Modern fonts used by Matplotlib. The fits and regional draws stay local.
The download stage retrieves the source polygons from their publishers.
Budget tens of gigabytes of free workspace **in addition to the saved fits**,
especially for Canadian coastline clipping, water overlays and geometry.
The Canadian strict operator contains approximately 10.3 million cells.
The thread setting controls Numba's draw-level work.

### Inputs

Complete the national MCMC, L-MQ, TMC, station diagnostics and VBC workflows
for UK, France and Canada. The regional adapter takes the mesh and station
data from `mesh/COUNTRY`, chain-ordered physical fields and shape from
`results/COUNTRY/mcmc/posterior`, and fitted Gaussian parameters, common
random draws, shifts and target identities from `results/COUNTRY` and
`vbc_comparison/COUNTRY`. Its checks use the completed station arrays,
VBC's `posterior_functionals.npz`, and the comparison region masks.
Keep each country's artifacts from the same fit. These checks bind all
methods to the same posterior and retain the recorded draw order.

The meshes use projected kilometres and the source polygons use projected
metres. The boundary scripts record the source arguments, output coordinate
systems and hashes. The mapped-land mask uses ONS December 2024 BGC, the
Sandre January 2025 regional polygons and the Statistics Canada 2021 census
boundaries. It intersects coastlines with GSHHG v2.3.7, removes mapped
lakes, restores lake islands and removes ponds. The additional CanVec
50k, 250k and 1m overlays use the DFO service. Download the administrative
and hydrographic inputs with their providers' applicable terms. The download
stage compares the six additional province files and 17 CanVec water query
results against the paper fingerprints in `boundary_source_hashes.csv`.
It records differing response bytes in `boundary_source_comparison.json`.
Live boundary services can change; retain the downloaded files and manifests
for subsequent runs.

### Stages and products

The public runner accepts each stage below individually. `--list` prints the
exact script paths and arguments for a stage, which also permits resuming an
interrupted long calculation at the individual command. Keep generated files
in the checkout where the fit was made while resuming. Geometry and posterior
draw checkpoints bind their inputs by fingerprint.

| Stage | Calculation and result |
| --- | --- |
| `download` | Fetch the official geometries, the GSHHG release and paginated CanVec water features. Verify the requested feature IDs against the downloaded records. |
| `geometry` | Clip the four UK nations, two French regions and Atlantic/Prairies to their fitted meshes. Save region-to-mesh arrays and physical-area Jacobians. |
| `detailed` | Evaluate the 100-year areal averages and exceedance fractions at 201 thresholds for every retained MCMC draw and the 20,000 paired Gaussian draws for each approximation. The adaptive bounds require a maximum area-fraction gap of 0.001. Draws are under `regional_area_experiments/outputs/COUNTRY`. |
| `partitions` | Construct the additional 11 French and four Canadian domains. Preserve the original detailed-region columns. Include the CanVec water correction and tighter Canadian Jacobian criterion for the four added regions. |
| `scalar` | Validate scalar exponential integration against the original detailed draws, then compute all remaining area averages. France and Canada's complete partition arrays are under `regional_full_partitions/outputs/COUNTRY`. |
| `sensitivity` | Compare coarse and strict physical-area Jacobians on the same corrected Canadian domain. The quantile and maximum CDF discrepancy changes are in `regional_full_partitions/sensitivity/Canada/strict_J_sensitivity.json`. |
| `analysis` | Compute empirical distributions, both interval tails, Monte Carlo diagnostics, finite-pool benchmarks and the regional attribution of the TMC shift. Generate all three manuscript regional figures. |

The country plots and threshold diagnostics are under
`regional_area_experiments/figures` and `regional_area_experiments/assessments`.
The full-partition summaries are `regional_full_partitions/scalar_summary.csv`
and `scalar_diagnostics.csv`. In `manuscript_followup/areal_benchmarks`,
`common_law_benchmarks.csv` and `tail_contents.csv` cover all 23 areal
averages and eight same-draw contrasts. The benchmark uses seed 0 and 200
replicate pairs, comparing 20,000 independent draws from the finite pooled
reference to within-chain circular blocks of length 250.

The scale/location decomposition in `manuscript_followup/areal_decomposition`
uses paired MQ and TMC draws, integrates the scale shift independently,
and checks the two components against the total on each draw. It writes
`all_detailed_region_attribution.csv`, `headline_region_attribution.csv`
and `areal_decomposition.tex`.

`area_figures/` contains the three PDFs and PNGs for regional CDFs,
exceedance-area differences and exceedance accuracy profiles. The matching
headline data and file checksums are in `area_tables/`.
