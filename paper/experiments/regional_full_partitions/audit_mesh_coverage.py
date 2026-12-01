"""Audit full official-region footprint support before any scalar target."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
import shapely
from shapely.geometry import shape


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / 'experiments/regional_area_experiments/boundaries'
FRANCE_CODES = ['11', '24', '27', '28', '32', '44', '52', '53', '75',
                '76', '84', '93', '94']
CANADA_GROUPS = {
    'canadas_north': ("Canada’s North", ['60', '61', '62']),
    'british_columbia': ('British Columbia', ['59']),
    'prairies': ('Prairies', ['46', '47', '48']),
    'ontario': ('Ontario', ['35']), 'quebec': ('Quebec', ['24']),
    'atlantic': ('Atlantic', ['10', '11', '12', '13'])}
SPEC = importlib.util.spec_from_file_location('partition_area',
                                             OLD / 'area_utils.py')
AREA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AREA)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry] if geometry.area > 0. else []
    if geometry.geom_type in ['MultiPolygon', 'GeometryCollection']:
        return [polygon for part in shapely.get_parts(geometry)
                for polygon in polygon_parts(part)]
    if geometry.area != 0.:
        raise ValueError('Nonpolygonal component has positive area')
    return []


def valid_polygonal(geometry):
    if geometry.is_valid and geometry.geom_type in ['Polygon', 'MultiPolygon']:
        return geometry
    fixed = shapely.make_valid(geometry)
    parts = polygon_parts(fixed)
    result = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)
    if not result.is_valid:
        result = shapely.union_all(parts, grid_size=.001)
    if result.is_empty or not result.is_valid:
        raise ValueError('Invalid official administrative footprint')
    return result


def load_country(country, allow_partial=False):
    if country == 'France':
        path = OLD / 'raw/france_sandre_2025.zip'
        with ZipFile(path) as archive:
            raw = json.loads(archive.read('Region2025.geojson'))
        project = Transformer.from_crs(4326, 2154, always_xy=True)
        rows = []
        for feature in raw['features']:
            props = feature['properties']
            if props['CdRegion'] not in FRANCE_CODES:
                continue
            geometry = shapely.transform(shape(feature['geometry']),
                                           project.transform,
                                           interleaved=False)
            rows.append((props['CdRegion'], props['LbRegion'], geometry))
        if {row[0] for row in rows} != set(FRANCE_CODES):
            raise ValueError('Incomplete metropolitan-region partition')
        return rows, 2154, [dict(path=str(path), sha256=digest(path))]

    old = OLD / 'raw/canada_statcan_2021_cbf.geojson'
    new = HERE / 'raw/canada_statcan_2021_missing_cbf.geojson'
    features = json.loads(old.read_text())['features']
    paths = [old]
    if new.exists():
        paths.append(new)
        features += json.loads(new.read_text())['features']
    else:
        for path in sorted((HERE / 'raw').glob('canada_2021_pr*_cbf.geojson')):
            paths.append(path)
            features += json.loads(path.read_text())['features']
    complete = {f['properties']['PRUID'] for f in features} == {
            '10', '11', '12', '13', '24', '35', '46', '47', '48', '59',
            '60', '61', '62'} and len(features) == 13
    if not complete and not allow_partial:
        raise ValueError('Canadian provinces/territories not an exact partition')
    rows = [(f['properties']['PRUID'], f['properties']['PRENAME'],
             shape(f['geometry'])) for f in features]
    return rows, 3347, [dict(path=str(p), sha256=digest(p)) for p in paths]


def audit_country(country, allow_partial=False):
    rows, crs, sources = load_country(country, allow_partial)
    mesh_path = ROOT / 'mesh' / country / 'mesh.npz'
    with np.load(mesh_path) as mesh:
        triangle_union = shapely.union_all(shapely.polygons(
            mesh['vertices'][mesh['triangles']] * 1000.))
    shapely.prepare(triangle_union)
    records = []
    for code, name, original in rows:
        geometry = valid_polygonal(original)
        area = AREA.geodesic_area(geometry, crs)
        covered = bool(triangle_union.covers(geometry))
        if covered:
            outside, unsupported = shapely.Polygon(), 0.
        else:
            difference = shapely.difference(geometry, triangle_union,
                                             grid_size=.001)
            parts = polygon_parts(difference)
            outside = (parts[0] if len(parts) == 1 else
                       shapely.MultiPolygon(parts))
            unsupported = AREA.geodesic_area(outside, crs)
        record = dict(country=country, source_code=code, region=name,
            official_footprint_area_km2=area,
            mesh_uncovered_footprint_area_km2=unsupported,
            mesh_covered_fraction=1. - unsupported / area,
            exact_native_mesh_covers_footprint=covered,
            source_make_valid_needed=not original.is_valid,
            planar_area_repair_m2=geometry.area - original.area)
        records.append(record)
        if not outside.is_empty:
            target = HERE / 'coverage_audit' / f'{country}_{code}_outside_mesh.wkb'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(shapely.to_wkb(outside))
            record['outside_geometry'] = str(target.relative_to(HERE))
            record['outside_geometry_sha256'] = digest(target)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    grouped = []
    if country == 'Canada':
        for key, (name, members) in CANADA_GROUPS.items():
            chosen = [r for r in records if r['source_code'] in members]
            total = sum(r['official_footprint_area_km2'] for r in chosen)
            outside = sum(r['mesh_uncovered_footprint_area_km2'] for r in chosen)
            grouped.append(dict(region_id=key, region=name, source_codes=members,
                available_source_codes=[r['source_code'] for r in chosen],
                missing_source_codes=sorted(set(members) - {
                    r['source_code'] for r in chosen}),
                complete_region_membership=len(chosen) == len(members),
                official_footprint_area_km2=total,
                mesh_uncovered_footprint_area_km2=outside,
                mesh_covered_fraction=1. - outside / total,
                exact_native_mesh_covers_footprint=all(r[
                    'exact_native_mesh_covers_footprint'] for r in chosen)))
    else:
        grouped = records
    complete = country == 'France' or len(records) == 13
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(),
        country=country, region_count=len(grouped), regions=grouped,
        administrative_members=records, source_files=sources,
        mesh=dict(path=str(mesh_path), sha256=digest(mesh_path), units='km'),
        native_crs=f'EPSG:{crs}', geometry_units='m',
        audit_domain='Full official cartographic administrative footprint; '
                     'includes inland water. Land-mask coverage is a '
                     'subsequent refinement if any footprint is unsupported.',
        area_method='WGS84 Geod after ring-wise native linear densification '
                    'at5km; no global geometry repair during area measurement.',
        difference_precision_m=.001, source_projection_modified=False,
        unsupported_target_truncated_or_extrapolated=False,
        complete_country_administrative_membership=complete,
        all_footprints_fully_mesh_covered=all(r[
            'exact_native_mesh_covers_footprint'] for r in records) and complete,
        generator_sha256=digest(Path(__file__)))
    write_json(HERE / 'coverage_audit' / f'{country}_official_coverage.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('countries', nargs='+', choices=['France', 'Canada'])
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    for country in args.countries:
        audit_country(country, args.allow_partial)


if __name__ == '__main__':
    main()
