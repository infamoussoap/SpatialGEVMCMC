"""Bind inherited columns to this run's verified detailed region results."""
import json
from pathlib import Path

from shapely.geometry import shape

from audit_mesh_coverage import CANADA_GROUPS, OLD, write_json
from prepare_france_boundaries import IDS, geometry_hash
from scalar_moments import file_hash


HERE = Path(__file__).resolve().parent
REGIONAL = OLD.parent
METHODS = ('MCMC', 'MQ', 'TAYLOR_THIRD', 'VBC')


def read_json(path):
    return json.loads(path.read_text())


def bind_regions():
    orders = {'France': list(IDS.values()), 'Canada': list(CANADA_GROUPS)}
    records = {}
    additions = {}

    for country, order in orders.items():
        boundary = OLD / f'{country}_regions.geojson'
        geometry = REGIONAL / 'cache' / country
        output = REGIONAL / 'outputs' / country
        complete = read_json(output / 'complete.json')

        if not complete['complete']:
            raise ValueError(f'Incomplete detailed regional run for {country}')

        domains = {f['properties']['region_id']: shape(f['geometry'])
                   for f in read_json(boundary)['features']}
        paths = {m: output / m / 'area_average.npy' for m in METHODS}
        hashes = {m: file_hash(p) for m, p in paths.items()}
        report = geometry / 'geometry_report.json'
        geometry_hashes = read_json(report)['arrays_sha256']

        records[country] = []
        for index, row in enumerate(read_json(output / 'regions.json')):
            key = row['region_id']
            full_index = order.index(key)
            records[country].append(dict(
                region_id=key, region=row['region'], full_index=full_index,
                old_region_index=index, old_boundary_path=str(boundary),
                old_boundary_sha256=file_hash(boundary),
                normalized_wkb_sha256=geometry_hash(domains[key]),
                old_geometry_report_path=str(report),
                old_geometry_report_sha256=file_hash(report),
                geometry_arrays_sha256=geometry_hashes,
                area_average_paths={m: str(p) for m, p in paths.items()},
                area_average_sha256=hashes))

        additions[country] = [key for key in order if key not in domains]

    write_json(HERE / 'reuse_map.json', dict(full_region_order=orders,
               new_region_order=additions, inherited=records))


def census_areas():
    raw = [OLD / 'raw/canada_statcan_2021_cbf.geojson']
    raw.extend(sorted((HERE / 'raw').glob('canada_2021_pr*_cbf.geojson')))
    provinces = {}
    for path in raw:
        for feature in read_json(path)['features']:
            props = feature['properties']
            provinces[props['PRUID']] = float(props['LANDAREA'])

    boundary = HERE / 'boundaries/Canada_all_regions.geojson'
    rows = []
    for feature in read_json(boundary)['features']:
        props = feature['properties']
        codes = CANADA_GROUPS[props['region_id']][1]
        rows.append(dict(region_id=props['region_id'],
                         census_land_area_km2=sum(provinces[c] for c in codes),
                         mapped_area_km2=props['full_region_area_km2']))

    write_json(HERE / 'coverage_audit/Canada_mapped_vs_census.json',
               dict(regions=rows))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['bind', 'census'])
    args = parser.parse_args()

    if args.operation == 'bind':
        bind_regions()
    else:
        census_areas()
