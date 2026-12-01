# Data sources and conditions

The replication bundle supplies annual observation tables and fixed
meshes. The data preparation guide describes cohort selection, input
hashes, and commands for retrieving provider archives.
[Observation preparation](paper/data/README.md)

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

## French temperature

The French inputs contain annual maxima of daily maximum shelter
temperature (TX, degrees Celsius) over 1996–2025, aggregated from the
daily files published by Météo-France. The selected cohort uses quality
codes 0 and 1 and covers metropolitan France including Corsica. The
source catalogue uses the Etalab Open Licence 2.0. Cite Météo-France,
*Données climatologiques de base – quotidiennes*, snapshot retrieved
25 October 2026.
[Dataset record](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-quotidiennes)
[Etalab Open Licence 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/)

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

Canada’s raw monthly observations can be downloaded from ECCC GeoMet.
[GeoMet monthly climate summaries](https://api.weather.gc.ca/collections/climate-monthly)

The Canadian fits under `Experiments/` and
`higher_resolution_canada_mesh/` use nonzero annual maxima with fixed
station coordinates. These fits exclude station histories `8101002_01`
and `8204195_01`, as documented in the station tables and audits.

## Meshes and geometry

Mesh coordinates are in kilometers. The UK uses EPSG:27700, France uses
EPSG:2154, and Canada uses EPSG:3347. Regional analyses use administrative
and hydrographic polygons. [Regional sources](paper/experiments/README.md)
`design_geometry.geojson` supplies the plotting/design geometry used by
the experiments. The supplied construction records do not fully identify
the upstream coastline dataset; the geometry is retained as an exact
experiment input rather than assigned an unsupported source license here.
Mesh vertices, triangle indices, station order, and FEM arrays are
supplied as study artifacts. The
observation arrays and station metadata retain the relevant data-source
conditions above.

Input hashes and exclusions are documented in `reference_results/` and
`paper/data/input_manifest.json`. The bundle manifest records the
distributed files. Code licensing and source-data licensing are separate; this bundle
does not apply a blanket software license to the observation data.
