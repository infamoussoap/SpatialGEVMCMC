"""Overwrite model inputs using the common annual-data selection rules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer
import scipy.sparse as ss


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.paths import target_paths
from package._shared.preprocessing import load_rules, select_annual
from package.mcmc import ObservationData, TriMesh


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def expected_days(year):
    return 365 + (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))


def badc_table(path):
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    start, stop = lines.index('data') + 1, lines.index('end data')
    return pd.read_csv(io.StringIO('\n'.join(lines[start:stop])), dtype=str)


def uk_file(path):
    text = path.read_text(encoding='utf-8-sig')
    if not text.rstrip().endswith('end data'):
        raise ValueError('Incomplete UK raw file: ' + str(path))
    lines = text.splitlines()
    start = lines.index('data') + 1
    reader = csv.DictReader(io.StringIO('\n'.join(lines[start:])))
    identifier = str(int(path.parent.parent.name.split('_', 1)[0]))
    year = int(path.stem.rsplit('_', 1)[-1])
    valid_dates, values = set(), []
    non_daily = invalid = 0
    for row in reader:
        if row['ob_date'] == 'end data':
            break
        try:
            daily = float(row['ob_day_cnt']) == 1
        except (ValueError, TypeError):
            daily = False
        if not daily:
            non_daily += 1
            continue

        try:
            amount = float(row['prcp_amt'])
        except (ValueError, TypeError):
            amount = math.nan
        if not math.isfinite(amount) or amount < 0:
            invalid += 1
            continue

        date = row['ob_date'][:10]
        if (int(date[:4]) != year
                or str(int(row['src_id'])) != identifier):
            raise ValueError('Unexpected station or year in ' + str(path))
        valid_dates.add(date)
        values.append((amount, date, row['prcp_amt_q']))

    result = dict(src_id=identifier, year=year,
        n_valid_daily_observations=len(valid_dates),
        n_valid_daily=len(valid_dates), expected_days=expected_days(year),
        n_non_daily_records=non_daily, n_invalid_daily_records=invalid,
        n_duplicate_daily_records=len(values) - len(valid_dates),
        source_file=str(path.relative_to(ROOT)))
    if values:
        amount, date, quality = min(values,
                                    key=lambda item: (-item[0], item[1]))
        result.update(annual_max_rainfall_mm=amount, max_date=date,
                      max_prcp_amt_q=quality)
    else:
        result.update(annual_max_rainfall_mm=math.nan, max_date=None,
                      max_prcp_amt_q=None)

    return result


def read_uk_audit(path):
    annual = pd.read_csv(path, dtype={'src_id': str})
    columns = ['src_id', 'station_name', 'historic_county', 'latitude',
               'longitude']
    metadata = annual[columns].drop_duplicates('src_id')
    return annual, metadata, 'src_id', 'annual_max_rainfall_mm'


def load_uk():
    raw = ROOT / 'data/raw_data/UK'
    manifest_path = raw / 'download_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if not manifest['complete'] or manifest['years'] != [1996, 2025]:
        raise ValueError('The complete 1996--2025 UK download is required')

    folder = ROOT / 'data/provenance/preprocessing_sources/UK'
    cache = folder / 'annual_maxima_audit.csv'
    validation = folder / 'source_validation.json'
    source = dict(download_manifest_sha256=file_hash(manifest_path),
                  quality_control=load_rules()['UK'], parser_version=1)
    if cache.exists() and validation.exists():
        previous = json.loads(validation.read_text())
        if (all(previous.get(key) == value for key, value in source.items())
                and previous.get('annual_audit_sha256') == file_hash(cache)):
            return read_uk_audit(cache)

    files = [raw / row['file'] for row in manifest['files']
             if row['kind'] == 'daily' and row['available']]
    if len(files) != manifest['daily_files']:
        raise ValueError('The UK download inventory is inconsistent')

    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for number, row in enumerate(pool.map(uk_file, files), 1):
            rows.append(row)
            if number % 5000 == 0:
                print(f'UK annual aggregation: {number}/{len(files)} files',
                      flush=True)

    annual = pd.DataFrame(rows)
    metadata = badc_table(raw / (
        'midas-open_uk-daily-rain-obs_dv-202607_station-metadata.csv'))
    metadata['src_id'] = metadata.src_id.map(lambda value: str(int(value)))
    metadata['station_name'] = metadata.station_file_name
    metadata = metadata.rename(columns={'station_latitude': 'latitude',
                                        'station_longitude': 'longitude'})
    metadata = metadata[['src_id', 'station_name', 'historic_county',
                         'latitude', 'longitude']]
    for name in ['latitude', 'longitude']:
        metadata[name] = pd.to_numeric(metadata[name], errors='coerce')

    annual = annual.merge(metadata, on='src_id', validate='many_to_one')
    if not np.isfinite(annual[['latitude', 'longitude']]).all().all():
        raise ValueError('UK station coordinates need investigation')

    folder.mkdir(parents=True, exist_ok=True)
    annual.to_csv(cache, index=False)
    write_json(validation, dict(source, daily_files=len(files),
        annual_blocks=len(annual), annual_audit_sha256=file_hash(cache)))

    return read_uk_audit(cache)


def load_canada():
    raw = ROOT / 'data/raw_data/Canada/monthly_snowfall_1987_2025.csv.gz'
    monthly = pd.read_csv(raw, dtype={'CLIMATE_IDENTIFIER': str})
    required = ['LATITUDE', 'LONGITUDE', 'STATION_NAME', 'CLIMATE_IDENTIFIER',
                'PROVINCE_CODE', 'LOCAL_YEAR', 'LOCAL_MONTH', 'TOTAL_SNOWFALL']
    monthly = monthly.dropna(subset=required)
    monthly = monthly.loc[monthly.LOCAL_YEAR.between(1996, 2025)]
    keys = ['CLIMATE_IDENTIFIER', 'LOCAL_YEAR']
    if monthly.duplicated(keys + ['LOCAL_MONTH']).any():
        raise ValueError('Duplicate Canadian station-month records')

    annual = monthly.groupby(keys).agg(
        max_monthly_snowfall_cm=('TOTAL_SNOWFALL', 'max'),
        months_with_snowfall_data=('LOCAL_MONTH', 'nunique'),
        n_valid_daily=('DAYS_WITH_VALID_SNOWFALL', 'sum'))
    annual = annual.reset_index().rename(columns={
        'CLIMATE_IDENTIFIER': 'climate_id', 'LOCAL_YEAR': 'year'})
    annual['expected_days'] = annual.year.map(expected_days)
    annual.n_valid_daily = annual.n_valid_daily.astype(int)
    source = ROOT / 'data/provenance/preprocessing_sources/Canada'
    metadata = pd.read_csv(source / 'station_year_metadata.csv',
                            dtype={'climate_id': str})
    annual = annual.merge(metadata, on=['climate_id', 'year'],
                           validate='one_to_one', how='outer', indicator=True)
    if not annual._merge.eq('both').all():
        raise ValueError('Canadian metadata no longer match raw station-years')
    annual = annual.drop(columns='_merge')
    locations = annual[['climate_id', 'latitude', 'longitude']]
    locations = locations.drop_duplicates().sort_values(
        ['climate_id', 'latitude', 'longitude'])
    suffix = locations.groupby('climate_id').cumcount().add(1)
    locations['fixed_station_id'] = (locations.climate_id + '_'
                                     + suffix.astype(str).str.zfill(2))
    location_keys = ['climate_id', 'latitude', 'longitude']
    annual = annual.merge(locations, on=location_keys, validate='many_to_one')
    stations = annual.sort_values('year').drop_duplicates('fixed_station_id')
    columns = ['fixed_station_id', 'station_name', 'latitude', 'longitude',
               'province']
    stations = stations[columns].copy()
    if load_rules()['Canada']['positive_annual_maxima_only']:
        annual = annual.loc[annual.max_monthly_snowfall_cm.gt(0)].copy()

    return annual, stations, 'fixed_station_id', 'max_monthly_snowfall_cm'


def load_france():
    folder = ROOT / 'data/provenance/preprocessing_sources/France'
    if not (folder / 'annual_maxima_audit.csv').is_file():
        source = ROOT / 'data/scripts/France/prepare_temperature.py'
        specification = importlib.util.spec_from_file_location(
            'france_daily_preprocessing', source)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        module.main()
    annual = pd.read_csv(folder / 'annual_maxima_audit.csv',
                          dtype={'station_id': str})
    annual = annual.loc[np.isfinite(annual.annual_max_temperature_c)
                        & annual.n_valid_daily.gt(0)].copy()
    if not annual.quality_at_max.isin([0, 1]).all():
        raise ValueError('Unexpected French quality flag')
    stations = pd.read_csv(folder / 'stations.csv', dtype={'station_id': str})

    return annual, stations, 'station_id', 'annual_max_temperature_c'


def prepare_case(dataset, stage):
    clean_folder = stage / 'data/clean_data' / dataset
    if clean_folder.exists():
        shutil.rmtree(clean_folder)
    loaders = dict(UK=load_uk, Canada=load_canada, France=load_france)
    annual, metadata, key, value = loaders[dataset]()
    rules = load_rules()
    primary, selected = select_annual(annual, key, value, rules)
    selected = selected.sort_values([key, 'year']).reset_index(drop=True)
    counts = selected.groupby(key).year.nunique()
    stations = metadata.loc[metadata[key].isin(counts.index)].copy()
    stations = stations.sort_values(key).reset_index(drop=True)
    stations['n_years'] = stations[key].map(counts).astype(int)
    stations['n_observations'] = stations.n_years
    if not stations[key].is_unique or len(stations) != len(counts):
        raise ValueError('Station metadata are incomplete or duplicated')

    crs = dict(UK=27700, Canada=3347, France=2154)[dataset]
    projection = Transformer.from_crs(4326, crs, always_xy=True)
    xy = np.column_stack(projection.transform(stations.longitude,
                                               stations.latitude)) / 1000
    stations['easting_km'], stations['northing_km'] = xy.T
    paths = target_paths(ROOT, dataset)
    mesh = TriMesh.load(paths['mesh'])
    matrix = mesh.station_matrix(xy)
    np.testing.assert_allclose(matrix @ mesh.vertices, xy, rtol=0, atol=1e-8)
    lookup = {identifier: i for i, identifier in enumerate(stations[key])}
    indices = selected[key].map(lookup).to_numpy(dtype=np.int64)
    observations = ObservationData(selected[value].to_numpy(), indices, xy,
                                   stations[key].tolist())

    clean_path = stage / paths['source_csv'].relative_to(ROOT)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    mesh_folder = stage / 'mesh' / dataset
    mesh_folder.mkdir(parents=True, exist_ok=True)
    if dataset == 'France':
        peak_xy = np.column_stack(projection.transform(selected.longitude,
                                                       selected.latitude))
        peak_xy /= 1000
        selected['easting_km'], selected['northing_km'] = peak_xy.T
        peaks = mesh.station_matrix(peak_xy)
        np.testing.assert_allclose(peaks @ mesh.vertices, peak_xy,
                                   rtol=0, atol=1e-8)
        ss.save_npz(mesh_folder / 'annual_peak_matrix.npz', peaks)
        selected.to_csv(mesh_folder / 'annual_maxima.csv', index=False)

    selected.to_csv(clean_path, index=False)
    stations.to_csv(clean_path.parent / 'stations.csv', index=False)
    stations.to_csv(mesh_folder / 'stations.csv', index=False)
    ss.save_npz(mesh_folder / 'station_matrix.npz', matrix)
    np.savez_compressed(mesh_folder / 'data.npz',
        values=observations.values, station_index=observations.station_index,
        station_xy=observations.station_xy,
        station_ids=np.asarray(observations.station_ids))
    processed = (stage / 'data/provenance/preprocessing_sources'
                 / dataset / 'selection_audit')
    processed.mkdir(parents=True, exist_ok=True)
    primary.to_csv(processed / 'annual_maxima_before_record_filter.csv',
                   index=False)
    primary_counts = primary.groupby(key).year.nunique()
    metadata = metadata.copy()
    years = metadata[key].map(primary_counts).fillna(0).astype(int)
    metadata['n_years'] = years
    metadata.to_csv(processed / 'all_stations.csv', index=False)
    annual.to_csv(processed / 'annual_maxima_audit.csv', index=False)

    coverage = primary.groupby('year').agg(
        n_stations_primary=(key, 'nunique'),
        n_primary_daily=('n_valid_daily', 'sum')).reset_index()
    coverage.to_csv(processed / 'coverage_by_year.csv', index=False)
    lengths = primary_counts.value_counts().reindex(range(1, 31), fill_value=0)
    lengths.rename_axis('n_years').rename('n_stations').to_csv(
        processed / 'record_length_distribution.csv', index=True)

    report = dict(dataset=dataset, **observations.audit(),
        minimum_valid_day_fraction=rules['minimum_valid_day_fraction'],
        minimum_accepted_years=rules['minimum_accepted_years'],
        first_year=rules['first_year'], last_year=rules['last_year'],
        mesh_vertices=mesh.n_vertices, geometry_unchanged=True,
        quality_control=rules[dataset], primary_annual_blocks=len(primary),
        minimum_observed_coverage=float(selected.completeness.min()),
        source_csv=str(paths['source_csv'].relative_to(ROOT)),
        prepared_utc=datetime.now(timezone.utc).isoformat())
    write_json(mesh_folder / 'data_audit.json', report)
    write_json(clean_path.parent / 'selection.json', report)
    summary_path = (ROOT / 'data/provenance/preprocessing_sources'
                    / dataset / 'summary.json')
    summary = (json.loads(summary_path.read_text())
               if summary_path.exists() else {})
    summary.update(
        primary_minimum_annual_fraction=rules['minimum_valid_day_fraction'],
        n_primary_stations=len(primary_counts), n_annual_maxima=len(primary),
        n_primary_daily=int(primary.n_valid_daily.sum()),
        model_minimum_station_years=rules['minimum_accepted_years'],
        model_stations=len(stations), model_annual_maxima=len(selected))
    write_json(processed / 'summary.json', summary)
    print(json.dumps(report), flush=True)

    return report


def commit_cases(stage, reports):
    manifest_path = ROOT / 'data/input_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    old_manifest = manifest_path.read_bytes()
    rollback = stage.parent / 'rollback'
    directories, changed = [], []

    try:
        for report in reports:
            dataset = report['dataset']
            prepared = stage / 'data/clean_data' / dataset
            current = ROOT / 'data/clean_data' / dataset
            backup = rollback / 'data/clean_data' / dataset
            if backup.exists():
                raise FileExistsError('Resolve an earlier rollback first')

            backup.parent.mkdir(parents=True, exist_ok=True)
            existed = current.exists()
            if existed:
                current.rename(backup)
            else:
                backup.mkdir()
            directories.append((current, prepared, backup, existed))
            prepared.rename(current)

            sources = [stage / 'mesh' / dataset,
                stage / 'data/provenance/preprocessing_sources' / dataset]
            for folder in sources:
                for path in folder.rglob('*'):
                    if not path.is_file():
                        continue

                    target = ROOT / path.relative_to(stage)
                    old = rollback / target.relative_to(ROOT)
                    existed = target.exists()
                    if existed:
                        old.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(target, old)

                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
                    changed.append((target, old, existed))

            paths = target_paths(ROOT, dataset)
            manifest[dataset].update(stations=report['stations'],
                observed_maxima=report['observed_maxima'],
                source_csv_sha256=file_hash(paths['source_csv']),
                stations_sha256=file_hash(paths['stations']),
                excluded_station_years=[], selection=load_rules())
            report_path = ROOT / 'data/provenance/preprocessing'
            extra = [report_path / (dataset + '.json')]
            extra += [ROOT / 'mesh' / dataset / name
                      for name in ['metadata.json', 'manifest.json']]
            for target in extra:
                if any(target == item[0] for item in changed):
                    continue

                old = rollback / target.relative_to(ROOT)
                existed = target.exists()
                if existed:
                    old.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, old)
                changed.append((target, old, existed))

            write_json(report_path / (dataset + '.json'), report)
            refresh_mesh_metadata(dataset, report)

        write_json(manifest_path, manifest)
        from package._shared.targets import load_target

        for report in reports:
            model, _, _ = load_target(report['dataset'])
            assert model.n_stations == report['stations']
            del model

    except Exception:
        manifest_path.write_bytes(old_manifest)
        for target, backup, existed in reversed(changed):
            if existed:
                shutil.copy2(backup, target)
            else:
                target.unlink(missing_ok=True)

        for current, prepared, backup, existed in reversed(directories):
            if current.exists():
                current.rename(prepared)
            if existed:
                backup.rename(current)
        raise

    shutil.rmtree(rollback)
    write_json(ROOT / 'data/provenance/preprocessing/selection.json',
               dict(rules=load_rules(), datasets=reports,
                    country_inference_run=False))


def refresh_mesh_metadata(dataset, report):
    folder = ROOT / 'mesh' / dataset
    path = folder / 'metadata.json'
    metadata = json.loads(path.read_text()) if path.exists() else {}
    old_validation = metadata.get('validation', {})
    if 'original_construction_station_count' not in metadata:
        reference = folder / 'construction_records/metadata.json'
        original = (json.loads(reference.read_text()).get('validation', {})
                    if reference.exists() else old_validation)
        metadata['original_construction_station_count'] = old_validation.get(
            'stations', original.get('stations', report['stations']))
    metadata['input_selection'] = report
    years = report['minimum_accepted_years']
    metadata['station_selection'] = (
        f"At least {years} accepted calendar years; "
        f"valid-day fraction >= {report['minimum_valid_day_fraction']}")
    metadata['observation_data_updated'] = True
    for name in ['stations', 'stations_inside']:
        if name in old_validation:
            old_validation[name] = report['stations']
    if 'annual_observations' in old_validation:
        old_validation['annual_observations'] = report['observed_maxima']
    if 'data_unchanged' in metadata:
        metadata['data_unchanged'] = False
    write_json(path, metadata)

    manifest_path = folder / 'manifest.json'
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    old_sources = manifest.get('source_sha256', {})
    renamed = {
        'data/clean_data/France/processed/stations_min10years.csv':
            'data/clean_data/France/stations.csv',
        'data/clean_data/France/processed/annual_maxima_1996_2025.csv':
            'data/clean_data/France/annual_maxima.csv'}
    if old_sources:
        manifest['source_sha256'] = {renamed.get(name, name): value
                                    for name, value in old_sources.items()}
    for name in manifest.get('source_sha256', {}):
        source = ROOT / name
        if source.is_file():
            manifest['source_sha256'][name] = file_hash(source)
    for group in ['input_sha256', 'output_sha256']:
        for name in manifest.get(group, {}):
            source = folder / name
            if source.is_file():
                manifest[group][name] = file_hash(source)
    if 'builder' in manifest:
        manifest['builder_sha256'] = file_hash(ROOT / manifest['builder'])
    manifest['selection'] = load_rules()
    write_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+',
                         choices=['UK', 'Canada', 'France'],
                         default=['UK', 'Canada', 'France'])
    parser.add_argument('--stage-only', action='store_true')
    args = parser.parse_args()
    stage = ROOT / 'tmp/preprocessing_70_10/staged'
    reports = [prepare_case(dataset, stage) for dataset in args.datasets]
    if not args.stage_only:
        commit_cases(stage, reports)


if __name__ == '__main__':
    main()
