# Rebuild the annual station observations

The national fits read the selected station-year tables in `data/clean_data`
and the fixed meshes in `mesh`. The commands below reconstruct those inputs
from the provider archives. Run them in the `paper` directory of a fresh
checkout with the Python environment used for inference.

## Fetch the observations

**UK rainfall.** The downloader requests a CEDA access token interactively
or reads the `CEDA_TOKEN` environment variable. It retrieves station
metadata and QC version 1 files for MIDAS Open daily rainfall release
202607. The window is 1996–2025. The October download occupied about
3.1 GiB. [CEDA release record](https://catalogue.ceda.ac.uk/uuid/88b5bdf6131e4c1cb7acb8bde984deda/)

```sh
python data/scripts/UK/download_midas.py
```

**French temperature.** The catalogue lists daily precipitation, temperature
and wind archives by department and period. The downloader takes the
periods covering 1996–2025 for departments 01–95, including Corsica in
department 20. It records the resource IDs and checksums. The paper used
190 archives retrieved on 25 October 2026, about 1 GiB. The filenames
and SHA-256 digests for that snapshot are in
`data/provenance/preprocessing_sources/France/source_archives.csv`.
Météo-France updates its historical and recent files on different
schedules, so a current resource can have a different digest while
keeping its URL. The second command rebuilds the daily TX audit.
[Météo-France catalogue](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-quotidiennes)

```sh
python data/scripts/France/download_meteofrance.py
python data/scripts/France/prepare_temperature.py
```

**Canadian snowfall.** The downloader pages through ECCC monthly summaries
by year and records the page checksums and record counts. The archive spans
1987–2025 as assembled for the original analysis. The annual selection step
uses 1996–2025. The assembly command verifies all downloaded pages before
writing the monthly table. The supplied station-year location metadata
bind station relocations to the same identifiers used in the fits. ECCC
can revise historical records. If the live station-years change, the join
with those metadata reports the mismatch.
[ECCC monthly collection](https://api.weather.gc.ca/collections/climate-monthly)

```sh
python data/scripts/Canada/download_eccc.py
python data/scripts/Canada/prepare_eccc.py
```

## Rebuild and compare the cohorts

The UK response is the largest valid one-day rainfall amount in a calendar
year. Duplicate dates count once toward coverage. The French response is
the largest observed TX with quality code 0 or 1. The Canadian response is
the largest available monthly snowfall total, in centimeters. Canadian
coverage sums the days with valid snowfall in the contributing months, and
the model uses positive annual maxima. Each country requires valid days
covering at least 70% of the calendar year and at least ten accepted years
per station. These rules are in `data/preprocessing.json`.

```sh
python data/scripts/prepare_annual_maxima.py --stage-only
```

This writes the candidate annual inputs under `tmp/preprocessing_70_10/staged/`
and the raw-data audits under `data/provenance/preprocessing_sources/`.
Compare the staged annual files with the SHA-256 digests recorded as
`source_csv_sha256` in `data/input_manifest.json`. The archived cohorts
have 64,190 station-years at 3,177 UK stations, 57,493 at 2,550 French
stations, and 13,954 at 819 Canadian stations. The frozen input checksums
identify the exact published data. Provider revisions can affect which years
pass coverage, annual maxima, and station coordinates.

To replace the clean inputs with the rebuilt observations, run the same
command without `--stage-only`. It also updates station projections and
the input manifest on the fixed triangular meshes. Use `--datasets UK`,
`--datasets France`, or `--datasets Canada` to select one country.
