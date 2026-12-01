# Data sources and conditions

## Experiments in arXiv:2611.40183v1

The paper reproduction inputs are in `paper/data/clean_data/` and
`paper/mesh/`. The UK and Canadian inputs use the providers and terms
below. The archived station exclusions in the section on Canadian
snowfall describe the earlier replication bundle. The paper cohorts,
selection rules, file hashes, and optional raw download and preparation
commands are documented with the new inputs.
[Paper observation preparation](paper/data/README.md)

The French inputs contain annual maxima of daily maximum shelter
temperature (TX, degrees Celsius) over 1996–2025, aggregated from the
daily files published by Météo-France. The selected cohort uses quality
codes 0 and 1 and covers metropolitan France including Corsica. The
source catalogue uses the Etalab Open Licence 2.0. Cite Météo-France,
*Données climatologiques de base – quotidiennes*, snapshot retrieved
25 October 2026.
[Dataset record](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-quotidiennes)
[Etalab Open Licence 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/)

Canada’s raw monthly observations can be downloaded from ECCC GeoMet.
[GeoMet monthly climate summaries](https://api.weather.gc.ca/collections/climate-monthly)

The fixed French mesh uses EPSG:2154 in kilometers. The regional workflow
uses separately sourced administrative and hydrographic polygons.
[Regional source versions and processing](paper/experiments/README.md)

## UK rainfall

The finalized UK CSV contains annual maxima of daily rainfall for
1996--2025, with station metadata, completeness counts, quality flags,
and MIDAS source-file identifiers. Model responses are in millimeters.

Source: Met Office (2026), *MIDAS Open: UK daily rainfall data, v202607*.
NERC EDS Centre for Environmental Data Analysis, published 23 July 2026.
[Dataset record and citation](https://catalogue.ceda.ac.uk/uuid/88b5bdf6131e4c1cb7acb8bde984deda/),
[DOI](https://doi.org/10.5285/88b5bdf6131e4c1cb7acb8bde984deda).

Contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
Retain the source attribution and dataset citation when redistributing or
using the derived data. The catalogue record identifies this release as
MIDAS Open and gives the applicable license. The CSV is an annual
aggregation prepared for this study, rather than an unmodified Met Office
daily-data product.

## Canadian snowfall

The finalized Canadian CSV contains annual maxima of **monthly snowfall**
for 1996--2025 in centimeters, with station identifiers and coordinates.
It is based on Environment and Climate Change Canada data. It is distinct
from an annual maximum of daily snowfall.

[Historical Climate Data](https://climate.weather.gc.ca/) is the source
service. The applicable
[ECCC data license agreement](https://climate.weather.gc.ca/prods_servs/attachment1_e.html)
allows redistribution subject to its conditions, including attribution,
no explicit charge for the ECCC data product, and passing on the same
redistribution restrictions. Read and agree to those conditions before
using the Canadian CSV or its derived observation arrays; any use is
acceptance under the source agreement. Data are supplied without a
warranty of completeness, quality, or accuracy. The source agreement,
including its liability and responsible-use provisions, governs use.

The earlier bundle contains a separate aggregation of nonzero annual
maxima with fixed station coordinates. That model excludes station
histories `8101002_01` and `8204195_01`, as documented in the station
tables and audits.

## Meshes and geometry

Mesh coordinates are in kilometers: UK EPSG:27700 and Canada EPSG:3347.
`design_geometry.geojson` supplies the plotting/design geometry used by
the experiments. The supplied construction records do not fully identify
the upstream coastline dataset; the geometry is retained as an exact
experiment input rather than assigned an unsupported source license here.
Mesh vertices, triangle indices, station order, and FEM arrays are
supplied as study artifacts. The
observation arrays and station metadata retain the relevant data-source
conditions above.

The original inputs, exclusions, and hashes are recorded under
`reference_results/`. The whole-bundle manifest records the distributed
files. Code licensing and source-data licensing are separate; this bundle
does not apply a blanket software license to the observation data.
