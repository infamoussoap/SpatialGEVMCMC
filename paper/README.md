# Reproduce arXiv:2611.40183v1

The fixed meshes and selected annual observations are included for all three
national fits. Analysts can rebuild the observation cohorts from the provider
archives. The regional workflow downloads its administrative and hydrographic
polygons from the sources described in its README. [Published paper](https://arxiv.org/abs/2611.40183v1)
[Observation preparation](data/README.md)
[Data sources and conditions](../DATA_SOURCES.md)

## Quick verification

Use Python 3.12 on macOS or Linux. On Windows, use WSL. From the repository
root, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
cd paper
python -m pip install -r requirements.txt
bash reproduce.sh check
```

The check verifies the hashes of the fixed observations and meshes, station
order and interpolation, the published cohort sizes, and selected numerical
claims from the reference CSVs. It also runs the Python tests.

## Run the experiments

Run these commands from `paper/`. To build figures, install LaTeX with
`latex` and `dvipng`, and Poppler with `pdftoppm`. See the Edinburgh and
regional READMEs for their system and source dependencies.

| Paper result | Command | Generated results |
| --- | --- | --- |
| National fits and station comparisons in Sections 4 and 5 and in the appendices | `bash reproduce.sh national` | `results/{UK,France,Canada}/` and `vbc_comparison/` contain the LR-S-HMC diagnostics and draws, L-MQ fit, TMC and VBC corrections, station comparisons, and northern station-maximum checks. |
| National tables, meshes, mean corrections, and local spread | `bash reproduce.sh national-assets` | `paper_support/fresh_run_assets/` |
| Edinburgh LR-S-HMC and Stan NUTS comparison, including tuning pilots and MCSE sensitivity | `Rscript nuts_comparison/install_dependencies.R` followed by `bash reproduce.sh edinburgh` | `paper_support/nuts_assets/` and `results/Edinburgh/workflow/`. [Edinburgh workflow](nuts_comparison/README.md) |
| Areal averages and contrasts, exceedance profiles, finite-pool checks, and paired shift attribution | `python -m pip install -r experiments/requirements-area.txt` followed by `bash reproduce.sh regional all` after the national fits | `experiments/area_figures/`, `experiments/area_tables/`, and the regional diagnostics. [Regional workflow](experiments/README.md) |
| VBC continuation sensitivity for Provence-Alpes-Côte d'Azur | `bash reproduce.sh paca` after the regional analyses | `vbc_comparison/France/paca_sensitivity.json`. [VBC workflow](vbc_comparison/README.txt) |
| Aligned JAX and TMB Gaussian construction | `Rscript tests/tmb/install_dependencies.R` followed by `bash reproduce.sh synthetic` | `tests/tmb/results_25x25/` contains ten synthetic comparisons with 625 mesh vertices, 100 stations, and 30 observations per station. |

Use `bash reproduce.sh national --countries France` to fit one national
case. The national and Edinburgh runners save phase status and use run
checkpoints. The regional runner also accepts individual stages, which can
be inspected with `bash reproduce.sh regional all --list`. With all
dependencies installed, `bash reproduce.sh all` runs the full sequence.

National fits retain five chains and use the published convergence screens
and scheduled continuations. The paper's fitted runs retained 5,000 draws
per chain for the UK and France and 13,000 for Canada. The recorded MCMC
sampler times were 13.23, 41.92, and 222.15 minutes respectively. Approximate
joint distributions use 20,000 draws with common random numbers across
methods. Edinburgh uses four chains with 5,000 retained draws per chain.
Wall time and diagnostic stopping points can vary with numerical libraries
and hardware. Plan for several hours and tens of gigabytes for saved national
fits, with additional time and disk space for the regional geometry,
especially the Canadian refinements.

## Published outputs

The original seven figure PDFs and the TeX table fragments in `reference/` come from arXiv v1.
The accompanying CSVs contain the timing components, Edinburgh Monte Carlo
comparisons, regional interval and common-law checks, and exceedance
summaries from the archived analysis. New runs write their own outputs at
the locations above. [Figures](reference/figures) · [Tables](reference/tables)
· [Edinburgh CSVs](reference/edinburgh) · [Regional CSVs](reference/regional)

### Appendix A parameter maps

The manuscript revision adds maps of GEV location and scale for each country.
The first column shows the retained MCMC means. The other columns show L-MQ
minus MCMC and L-MQ-TMC minus MCMC on the same color scale within each row.
Each fit has one common shape parameter. The two approximation differences
for shape coincide because TMC preserves the L-MQ shape distribution.

| Figure | MCMC mean shape | L-MQ minus MCMC | L-MQ-TMC minus MCMC |
| --- | ---: | ---: | ---: |
| [UK rainfall](reference/figures/gev_parameter_means_uk.pdf) | 0.07098 | −0.000058 | −0.000058 |
| [French temperature](reference/figures/gev_parameter_means_france.pdf) | −0.20870 | −0.000237 | −0.000237 |
| [Canadian snowfall](reference/figures/gev_parameter_means_canada.pdf) | 0.02080 | −0.000373 | −0.000373 |

After the national fits and the [regional workflow](experiments/README.md)
through the `partitions` stage, run the following from `paper/`.

```sh
bash reproduce.sh parameter-maps
```

The command uses the saved draws, Gaussian fits, and mapped-land boundaries.
It writes PDF and PNG files to `paper_support/fresh_run_assets/figures/` and
prints the shape summaries for the captions. For the MCMC scale maps, it
interpolates log scale on the mesh and exponentiates within each retained draw
before averaging.
