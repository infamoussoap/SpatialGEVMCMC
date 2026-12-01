"""Prepare audited 1996–2025 Météo-France TX station-year maxima.

The main series uses QTX 0/1 and the configured full-year daily coverage.
Station-length selection is applied by select_paper_data.py afterward.
"""
from datetime import datetime, timezone
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / 'data/raw_data/France'
OUTPUT = ROOT / 'data/provenance/preprocessing_sources/France'
YEARS = np.arange(1996, 2026)
RULES = json.loads((ROOT / 'data/preprocessing.json').read_text())
MINIMUM_COVERAGE = RULES['minimum_valid_day_fraction']
COLUMNS = ['NUM_POSTE', 'NOM_USUEL', 'LAT', 'LON', 'ALTI', 'AAAAMMJJ',
           'TX', 'QTX', 'TN', 'QTN', 'TM', 'QTM']
RENAME = dict(NUM_POSTE='station_id', NOM_USUEL='station_name',
    LAT='latitude', LON='longitude', ALTI='altitude_m', AAAAMMJJ='date',
    TX='tx_c', QTX='qtx', TN='tn_c', QTN='qtn', TM='tm_c', QTM='qtm')


def annual_table(daily, station_ids, allowed_quality, source_counts):
    valid = daily[daily.qtx.isin(allowed_quality)].copy()
    valid['may_sep'] = valid.date.mod(10000).between(501, 930)
    groups = valid.groupby(['station_id', 'year'], sort=False)
    counts = groups.agg(n_valid_daily=('tx_c', 'size'),
        n_valid_may_sep=('may_sep', 'sum'),
        annual_max_temperature_c=('tx_c', 'max'))

    index = pd.MultiIndex.from_product([station_ids, YEARS],
                                      names=['station_id', 'year'])
    result = counts.reindex(index).reset_index()
    result['n_valid_daily'] = result.n_valid_daily.fillna(0).astype(int)
    result['n_valid_may_sep'] = result.n_valid_may_sep.fillna(0).astype(int)
    years = result.year.to_numpy()
    result['expected_days'] = 365 + ((years % 4 == 0)
        & ((years % 100 != 0) | (years % 400 == 0))).astype(int)
    result['completeness'] = result.n_valid_daily / result.expected_days
    result['may_sep_completeness'] = result.n_valid_may_sep / 153

    result['passes_primary'] = (result.n_valid_daily.gt(0)
                                & result.completeness.ge(MINIMUM_COVERAGE))
    for threshold in (70, 90, 95, 98, 100):
        result[f'passes_annual_{threshold}'] = (
            result.completeness >= threshold / 100)

    result['passes_summer_95'] = result.may_sep_completeness >= .95
    result = result.merge(source_counts, how='left',
                          on=['station_id', 'year'], validate='one_to_one')
    result['n_source_rows'] = result.n_source_rows.fillna(0).astype(int)

    if not valid.empty:
        peak_index = groups.tx_c.idxmax()
        peaks = valid.loc[peak_index, ['station_id', 'year', 'date', 'qtx',
            'latitude', 'longitude', 'altitude_m']]
        peaks = peaks.rename(columns={'date': 'max_date',
                                      'qtx': 'quality_at_max'})
        result = result.merge(peaks, how='left', on=['station_id', 'year'],
                              validate='one_to_one')

    return result


def save_csv(frame, name):
    frame.to_csv(OUTPUT / name, index=False, float_format='%.8g')


def main(keep_daily=False):
    started = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RAW / 'download_manifest.json').read_text())
    if not manifest['complete'] or not manifest['archives']:
        raise ValueError('Complete the French archive download first')
    by_department = {}

    for row in manifest['archives']:
        by_department.setdefault(row['department'], []).append(row)

    all_annual, alternate_annual = [], []
    source_stations, station_records, source_ledger = [], [], []
    quality_counts, seen_stations = {}, set()
    consistency, coordinate_records = [], []
    total_rows, total_window_rows, daily_count = 0, 0, 0
    daily_path = OUTPUT / 'daily_temperature_1996_2025.csv.gz'

    context = (gzip.open(daily_path, 'wt', compresslevel=5)
               if keep_daily else nullcontext())
    with context as daily_output:
        for department, archives in sorted(by_department.items()):
            frames = []

            for archive in sorted(archives, key=lambda row: row['name']):
                path = RAW / 'archives' / archive['name']
                n_rows, n_window = 0, 0
                chunks = pd.read_csv(path, sep=';', usecols=COLUMNS,
                    dtype={'NUM_POSTE': str}, chunksize=300000,
                    encoding='utf-8-sig')

                for chunk in chunks:
                    n_rows += len(chunk)
                    chunk = chunk[chunk.AAAAMMJJ.between(19960101, 20251231)]
                    n_window += len(chunk)
                    if not chunk.empty:
                        frames.append(chunk.rename(columns=RENAME))

                source_ledger.append(dict(file=archive['name'],
                    department=department, n_archive_rows=n_rows,
                    n_window_rows=n_window, full_gzip_read=True))
                total_rows += n_rows
                total_window_rows += n_window

            frame = pd.concat(frames, ignore_index=True)
            frame.station_id = frame.station_id.str.zfill(8)
            frame['year'] = frame.date // 10000
            frame = frame.sort_values(['station_id', 'date'])
            assert not frame.duplicated(['station_id', 'date']).any()
            ids = set(frame.station_id.unique())
            assert not seen_stations.intersection(ids)
            seen_stations.update(ids)

            metadata = frame.groupby('station_id', sort=False).tail(1)
            metadata = metadata[['station_id', 'station_name', 'latitude',
                                 'longitude', 'altitude_m', 'date']].copy()
            metadata['department_file'] = department
            metadata = metadata.rename(columns={'date': 'last_source_date'})
            source_stations.append(metadata)
            counts = frame.groupby(['station_id', 'year']).size()
            counts = counts.rename('n_source_rows').reset_index()

            finite = frame[np.isfinite(frame.tx_c)].copy()
            if finite.empty:
                continue

            finite['valid_primary'] = finite.qtx.isin([0, 1])
            if keep_daily:
                finite.to_csv(daily_output, index=False,
                              header=daily_count == 0, float_format='%.8g')
            daily_count += len(finite)
            daily_ids = sorted(finite.station_id.unique())

            for quality, count in finite.qtx.fillna(-1).value_counts().items():
                key = str(int(quality))
                quality_counts[key] = quality_counts.get(key, 0) + int(count)

            annual = annual_table(finite, daily_ids, [0, 1], counts)
            alternate = annual_table(finite, daily_ids, [0, 1, 9], counts)
            any_counts = finite.groupby(['station_id', 'year']).size()
            any_counts = any_counts.rename('n_daily_finite').reset_index()
            annual = annual.merge(any_counts, how='left',
                on=['station_id', 'year'], validate='one_to_one')
            annual.n_daily_finite = annual.n_daily_finite.fillna(0).astype(int)
            all_annual.append(annual)
            alternate_annual.append(alternate)

            stations = finite.groupby('station_id', sort=False).tail(1)
            stations = stations[['station_id', 'station_name', 'latitude',
                'longitude', 'altitude_m', 'date']].copy()
            stations = stations.rename(columns={'date': 'last_tx_date'})
            stations['department_file'] = department
            detail = finite.groupby('station_id').agg(
                n_daily_finite=('tx_c', 'size'),
                n_daily_valid=('valid_primary', 'sum'),
                first_tx_date=('date', 'min'))
            stations = stations.merge(detail, on='station_id',
                                      validate='one_to_one')
            station_records.append(stations)

            coords = finite.groupby(['station_id', 'latitude', 'longitude',
                'altitude_m'], dropna=False).agg(first_date=('date', 'min'),
                    last_date=('date', 'max'), n_daily_finite=('date', 'size'))
            coordinate_records.append(coords.reset_index())
            bad = finite[(finite.tn_c > finite.tx_c)
                         | (finite.tm_c > finite.tx_c)]
            if not bad.empty:
                consistency.append(bad[['station_id', 'date', 'tx_c', 'qtx',
                                        'tn_c', 'qtn', 'tm_c', 'qtm']])

            if int(department) % 5 == 0:
                print(f'Department {department}/95; '
                      f'{daily_count:,} finite daily TX', flush=True)

    annual = pd.concat(all_annual, ignore_index=True)
    alternate = pd.concat(alternate_annual, ignore_index=True)
    stations = pd.concat(station_records, ignore_index=True)
    accepted = annual[annual.passes_primary].copy()
    counts = annual.groupby('station_id').agg(
        n_years=('passes_primary', 'sum'),
        n_years_95=('passes_annual_95', 'sum'),
        n_years_100=('passes_annual_100', 'sum'))
    any_counts = annual.assign(any=annual.n_daily_finite > 0).groupby(
        'station_id')['any'].sum().rename('n_years_any')
    stations = stations.merge(counts, on='station_id', validate='one_to_one')
    stations = stations.merge(any_counts, on='station_id',
                              validate='one_to_one').sort_values('station_id')
    coordinates = pd.concat(coordinate_records, ignore_index=True)
    positions = coordinates.groupby('station_id').size()
    stations['n_reported_positions'] = stations.station_id.map(positions)
    primary_stations = stations[stations.n_years > 0]

    coverage = annual.groupby('year').agg(
        n_stations_primary=('passes_primary', 'sum'),
        n_stations_95=('passes_annual_95', 'sum'),
        n_stations_100=('passes_annual_100', 'sum'),
        n_daily_valid=('n_valid_daily', 'sum'))
    coverage['n_stations_any'] = annual.assign(any=annual.n_daily_finite > 0
        ).groupby('year')['any'].sum()
    coverage['n_primary_daily'] = accepted.groupby('year').n_valid_daily.sum()
    coverage = coverage.reset_index()
    record_lengths = stations.n_years.value_counts().reindex(
        range(31), fill_value=0).sort_index().rename_axis('n_years')
    record_lengths = record_lengths.rename('n_stations').reset_index()
    sensitivities = []

    for name, selected in [
        ('Any finite daily TX, any coverage',
         annual[annual.n_daily_finite > 0]),
        ('Validated TX, any coverage', annual[annual.n_valid_daily > 0]),
        (f'Primary: annual >={100 * MINIMUM_COVERAGE:g}%', accepted),
        ('Annual >=95%', annual[annual.passes_annual_95]),
        ('Annual >=98%', annual[annual.passes_annual_98]),
        ('Annual 100%', annual[annual.passes_annual_100]),
        ('Primary annual coverage, May-Sep >=95%',
         accepted[accepted.passes_summer_95]),
        ('Primary, station >=10 years', accepted[accepted.station_id.isin(
            stations.loc[stations.n_years >= 10, 'station_id'])]),
        ('QTX 0/1/9, primary annual coverage',
         alternate[alternate.passes_primary])]:
        sensitivities.append(dict(screen=name,
            n_stations=selected.station_id.nunique(), n_annual=len(selected)))

    save_csv(annual, 'annual_maxima_audit.csv')
    save_csv(accepted, 'annual_maxima_1996_2025.csv')
    save_csv(alternate[alternate.passes_primary],
             'annual_maxima_quality_019.csv')
    save_csv(stations, 'stations.csv')
    save_csv(primary_stations, 'stations_primary.csv')
    save_csv(pd.concat(source_stations), 'all_source_stations.csv')
    save_csv(coordinates, 'reported_station_coordinates.csv')
    save_csv(coverage, 'coverage_by_year.csv')
    save_csv(record_lengths, 'record_length_distribution.csv')
    save_csv(pd.DataFrame(sensitivities), 'selection_sensitivity.csv')
    save_csv(pd.DataFrame(source_ledger), 'archive_read_audit.csv')
    flag_columns = ['station_id', 'date', 'tx_c', 'qtx', 'tn_c', 'qtn', 'tm_c',
                    'qtm']
    consistency_frame = (pd.concat(consistency) if consistency else
                         pd.DataFrame(columns=flag_columns))
    save_csv(consistency_frame, 'daily_consistency_flags.csv')

    validation = dict(complete_archive_download=manifest['complete'],
        all_archives_read_to_eof=(len(source_ledger)
                                  == len(manifest['archives'])),
        unique_station_dates=True, station_ids_disjoint_by_department=True,
        annual_keys_unique=not annual.duplicated(['station_id', 'year']).any(),
        annual_counts_valid=bool((annual.n_valid_daily
                                  <= annual.expected_days).all()),
        daily_count_reconciles=(int(stations.n_daily_finite.sum())
                                == daily_count),
        valid_daily_count_reconciles=int(stations.n_daily_valid.sum())
            == int(annual.n_valid_daily.sum()),
        annual_count_reconciles=int(stations.n_years.sum()) == len(accepted),
        yearly_counts_reconcile=int(coverage.n_stations_primary.sum())
            == len(accepted),
        complete_30_year_grid=len(annual) == 30 * len(stations),
        valid_coordinates=bool((stations.latitude.between(41, 52)
            & stations.longitude.between(-6, 10)).all()))
    assert all(validation.values()), validation
    maxima = accepted.annual_max_temperature_c
    summary = dict(window=['1996-01-01', '2025-12-31'], variable='TX',
        units='degrees Celsius', scope='Metropolitan France + Corsica',
        primary_quality_codes=[0, 1],
        primary_minimum_annual_fraction=MINIMUM_COVERAGE,
        minimum_station_years=1, n_archives=len(source_ledger),
        n_archive_rows=total_rows,
        n_window_source_rows=total_window_rows,
        n_source_stations=len(seen_stations),
        n_stations_any_tx=len(stations),
        n_daily_finite=daily_count,
        n_daily_valid=int(stations.n_daily_valid.sum()),
        n_primary_stations=len(primary_stations),
        n_annual_maxima=len(accepted),
        n_primary_daily=int(accepted.n_valid_daily.sum()),
        record_length_quantiles=primary_stations.n_years.quantile(
            [0, .25, .5, .75, 1]).to_dict(),
        n_stations_30_years=int((stations.n_years == 30).sum()),
        n_stations_below_5_years=int(stations.n_years.between(1, 4).sum()),
        n_stations_10plus_years=int((stations.n_years >= 10).sum()),
        annual_max_range_c=[float(maxima.min()), float(maxima.max())],
        annual_max_median_c=float(maxima.median()),
        quality_counts=quality_counts,
        n_consistency_flags=len(consistency_frame),
        n_stations_multiple_reported_positions=int(
            (stations.n_reported_positions > 1).sum()),
        peak_date_convention='first reference date attaining annual maximum',
        coordinate_convention='last finite TX date in window for maps; '
            'peak-date row for annual maxima; not a full relocation history',
        annual_date_convention='Meteo-France supplied reference-date year',
        prepared_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_s=time.perf_counter() - started)
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUTPUT / 'validation.json').write_text(
        json.dumps(validation, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
