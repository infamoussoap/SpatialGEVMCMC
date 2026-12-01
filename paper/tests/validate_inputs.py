"""Verify raw archives, selected annual inputs, meshes and station order."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy.sparse as ss


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from package._shared.paths import target_paths
from package._shared.preprocessing import load_rules
from package.mcmc import TriMesh


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_raw():
    france = ROOT / 'data/raw_data/France'
    manifest = json.loads((france / 'download_manifest.json').read_text())
    for row in manifest['archives']:
        path = france / 'archives' / row['name']
        assert path.stat().st_size == row['bytes']
        if row['bytes'] <= 10_000_000:
            assert digest(path) == row['sha256']

    canada = ROOT / 'data/raw_data/Canada'
    years = json.loads((canada / 'manifest.json').read_text())
    pages = 0
    for year in years:
        for page in year['pages']:
            path = canada / str(year['year']) / page['file']
            payload = gzip.decompress(path.read_bytes())
            assert hashlib.sha256(payload).hexdigest() == (
                page['sha256_uncompressed'])
            pages += 1

    uk = ROOT / 'data/raw_data/UK'
    inventory = json.loads((uk / 'download_manifest.json').read_text())
    assert inventory['complete'] and inventory['years'] == [1996, 2025]
    daily = 0
    for row in inventory['files']:
        if not row['available']:
            continue

        path = uk / row['file']
        assert path.stat().st_size == row['bytes']
        daily += row['kind'] == 'daily'

    assert daily == inventory['daily_files']
    return dict(france_archives=len(manifest['archives']),
                canada_years=len(years), canada_pages=pages,
                uk_daily_files=daily, uk_years=inventory['years'],
                uk_download_complete=True)


def verify_cases():
    expected = json.loads((ROOT / 'data/input_manifest.json').read_text())
    records = []
    for dataset, audit in expected.items():
        paths = target_paths(ROOT, dataset)
        for name, field in [('source_csv', 'source_csv_sha256'),
                             ('stations', 'stations_sha256'),
                             ('mesh', 'mesh_sha256')]:
            assert digest(paths[name]) == audit[field]

        key = ('src_id' if dataset == 'UK' else 'station_id'
               if dataset == 'France' else 'fixed_station_id')
        stations = pd.read_csv(paths['stations'], dtype={key: str})
        annual = pd.read_csv(paths['source_csv'], dtype={key: str})
        annual = annual.loc[annual[key].isin(stations[key])]
        count = annual.groupby(key).year.nunique().reindex(stations[key])
        rules = load_rules()
        assert audit['selection'] == rules
        assert count.ge(rules['minimum_accepted_years']).all()
        assert (annual.n_valid_daily / annual.expected_days).ge(
            rules['minimum_valid_day_fraction']).all()
        column = 'n_years' if dataset == 'France' else 'n_observations'
        np.testing.assert_array_equal(count, stations[column])
        mesh = TriMesh.load(paths['mesh'])
        xy = stations[['easting_km', 'northing_km']].to_numpy(dtype=float)
        A = mesh.station_matrix(xy)
        np.testing.assert_allclose(A @ mesh.vertices, xy, atol=1e-8)
        np.testing.assert_allclose(np.asarray(A.sum(axis=1)).ravel(), 1.,
                                   atol=1e-12)

        saved = paths['geometry'] / 'station_matrix.npz'
        if not saved.exists():
            saved = (paths['geometry'] / 'construction_records'
                     / 'station_matrix.npz')

        if saved.exists():
            difference = A - ss.load_npz(saved)
            assert np.max(abs(difference.data), initial=0) < 1e-10

        assert mesh.n_vertices == audit['mesh_vertices']
        assert len(stations) == audit['stations']
        assert len(annual) == audit['observed_maxima']
        records.append(dict(dataset=dataset, mesh_vertices=mesh.n_vertices,
            stations=len(stations), observed_maxima=len(annual),
            hashes_passed=True, interpolation_passed=True))
        print(dataset, records[-1], flush=True)

    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', action='store_true',
                        help='also verify the downloaded provider archives')
    args = parser.parse_args()

    report = dict(datasets=verify_cases(), passed=True)
    if args.raw:
        report['raw'] = verify_raw()

    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
