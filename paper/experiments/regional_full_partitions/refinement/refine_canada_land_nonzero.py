"""Refine new Canadian land domains with verified official CanVec water."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import mapping, shape


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
OLD = ROOT / 'experiments/regional_area_experiments/boundaries'
GRID = .001
REGIONS = ['canadas_north', 'british_columbia', 'ontario', 'quebec']
sys.path.insert(0, str(BASE))
from common_land import polygonal


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WATER = load_module('frozen_water', OLD / 'audit_canada_water.py')
AREA = load_module('frozen_area', OLD / 'area_utils.py')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)
                         + '\n')
    temporary.replace(path)


def write_geometry(path, geometry):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(shapely.to_wkb(geometry))
    temporary.replace(path)


def prepare_baselines():
    source = BASE / 'boundaries/Canada_regions.geojson'
    payload = json.loads(source.read_text())
    for feature in payload['features']:
        key = feature['properties']['region_id']
        folder = HERE / 'baseline' / key
        path = folder / 'region.wkb'
        geometry = shape(feature['geometry'])
        if path.exists():
            existing = shapely.from_wkb(path.read_bytes())
            if not existing.equals_exact(geometry, 0.):
                raise ValueError('Existing baseline geometry differs')
        else:
            write_geometry(path, geometry)
        write_json(folder / 'region.json', dict(
            properties=feature['properties'], crs=payload['crs'],
            source_path=str(source), source_sha256=digest(source),
            geometry_sha256=digest(path)))
    print('Four GSHHG baseline WKB files ready', flush=True)


def source_records(key):
    records = []
    for layer in [7, 23, 35]:
        folder = HERE / 'raw' / f'canvec_water_{layer}_{key}'
        path = folder / 'download_manifest.json'
        manifest = json.loads(path.read_text())
        if not manifest.get('complete'):
            raise ValueError('Official water source is not complete')
        if (manifest['output_crs'] != 'EPSG:3347'
                or manifest['maximum_allowable_offset_m'] != 20):
            raise ValueError('Official water source geometry settings differ')
        expected = manifest['expected_ids']
        actual = []
        for page in manifest['pages']:
            page_path = folder / page['file']
            if digest(page_path) != page['sha256']:
                raise ValueError('Verified water page changed')
            value = json.loads(page_path.read_text())
            actual.extend(f['properties']['OBJECTID']
                          for f in value['features'])
        if actual != expected or len(actual) != len(set(actual)):
            raise ValueError('Official water source ID sequence differs')
        records.append(dict(layer=layer, folder=folder, manifest=manifest,
                            manifest_sha256=digest(path)))
    return records


def round_water(features, layer, precision):
    pieces = []
    for feature in features:
        original = shape(feature['geometry'])
        if original.is_empty:
            precision['empty_source_features'] += 1
            continue
        fixed = WATER.polygonal(shapely.make_valid(original)
            if not original.is_valid else original, 'source', precision)
        if not original.is_valid:
            precision['validity_repairs'].append(dict(layer=layer,
                objectid=feature['properties']['OBJECTID'],
                before_area_m2=original.area, after_area_m2=fixed.area))
        if fixed.is_empty or fixed.area == 0.:
            precision['empty_source_features'] += 1
            continue
        rounded = WATER.polygonal(shapely.set_precision(fixed, GRID),
                                   'rounded_source', precision)
        before = shapely.get_parts(fixed)
        after = shapely.get_parts(rounded)
        precision['positive_parts_before_rounding'] += len(before)
        precision['positive_parts_after_rounding'] += len(after)
        precision['holes_before_rounding'] += int(np.sum(
            shapely.get_num_interior_rings(before)))
        precision['holes_after_rounding'] += int(np.sum(
            shapely.get_num_interior_rings(after)))
        for part in before:
            if shapely.set_precision(part, GRID).is_empty:
                precision['collapsed_positive_parts'] += 1
                precision['collapsed_positive_area_m2'] += part.area
        difference = abs(rounded.area - fixed.area)
        precision['absolute_rounding_area_change_sum_m2'] += difference
        precision['maximum_rounding_area_change_m2'] = max(
            precision['maximum_rounding_area_change_m2'], difference)
        precision['source_perimeter_sum_m'] += fixed.length
        precision['source_feature_count'] += 1
        if not rounded.is_empty:
            pieces.append(rounded)
    return pieces


def page_water(domain, source, page, output, configuration):
    path = source['folder'] / page['file']
    cache = output / 'pages' / f"{source['layer']}_{path.stem}.wkb"
    audit_path = cache.with_suffix('.json')
    signature = dict(configuration, page_sha256=page['sha256'],
                     manifest_sha256=source['manifest_sha256'])
    if cache.exists() and audit_path.exists():
        audit = json.loads(audit_path.read_text())
        if (audit['configuration'] == signature
                and audit['water_sha256'] == digest(cache)):
            return shapely.from_wkb(cache.read_bytes()), audit['precision']
        raise ValueError('Water page checkpoint has different inputs')
    precision = dict(empty_source_features=0, validity_repairs=[],
        positive_parts_before_rounding=0, positive_parts_after_rounding=0,
        holes_before_rounding=0, holes_after_rounding=0,
        collapsed_positive_parts=0, collapsed_positive_area_m2=0.,
        absolute_rounding_area_change_sum_m2=0.,
        maximum_rounding_area_change_m2=0., source_perimeter_sum_m=0.,
        source_feature_count=0)
    features = json.loads(path.read_text())['features']
    pieces = round_water(features, source['layer'], precision)
    selected = [part for part, keep in zip(pieces,
                shapely.intersects(domain, pieces)) if keep]
    union = shapely.union_all(selected, grid_size=GRID)
    clipped = WATER.polygonal(shapely.intersection(union, domain,
        grid_size=GRID), 'page_clip', precision)
    if not clipped.is_valid:
        raise ValueError('Invalid clipped water page')
    write_geometry(cache, clipped)
    write_json(audit_path, dict(configuration=signature,
        water_sha256=digest(cache), precision=precision,
        selected_features=len(selected)))
    return clipped, precision


def refine_region(key):
    baseline_folder = HERE / 'baseline' / key
    baseline_path = baseline_folder / 'region.wkb'
    record = json.loads((baseline_folder / 'region.json').read_text())
    if digest(baseline_path) != record['geometry_sha256']:
        raise ValueError('Frozen baseline changed')
    original = shapely.from_wkb(baseline_path.read_bytes())
    domain = polygonal(shapely.set_precision(original, GRID))
    shapely.prepare(domain)
    sources = source_records(key)
    output = HERE / 'work' / key
    configuration = dict(region_id=key, grid_m=GRID,
        baseline_sha256=digest(baseline_path),
        generator_sha256=digest(Path(__file__)),
        polygon_helper_sha256=digest(OLD / 'audit_canada_water.py'))
    chunks, page_audits = [], []
    for source in sources:
        for index, page in enumerate(source['manifest']['pages']):
            clipped, precision = page_water(domain, source, page, output,
                                              configuration)
            if not clipped.is_empty:
                chunks.append(clipped)
            page_audits.append(precision)
            print(key, source['layer'], 'clipped page', index,
                  len(source['manifest']['pages']), flush=True)
    precision = {}
    water = WATER.polygonal(shapely.union_all(chunks, grid_size=GRID),
                             'regional_water_union', precision)
    write_geometry(output / 'local_water.wkb', water)
    islands_path = BASE / 'mask_cache/Canada/level_3.wkb'
    islands = shapely.from_wkb(islands_path.read_bytes())
    protected = WATER.polygonal(shapely.intersection(islands, domain,
        grid_size=GRID), 'protected_islands', precision)
    water = WATER.polygonal(shapely.difference(water, protected,
        grid_size=GRID), 'water_without_islands', precision)
    refined = WATER.polygonal(shapely.difference(domain, water,
        grid_size=GRID), 'final_land', precision)
    if not refined.is_valid or refined.is_empty:
        raise ValueError('Invalid refined mapped-land region')
    extra = shapely.difference(refined, domain, grid_size=GRID).area
    allowance = min(GRID * domain.length, 1e-8 * domain.area)
    if extra > allowance:
        raise ValueError('Refined polygon adds material land')
    with np.load(ROOT / 'mesh/Canada/mesh.npz') as mesh:
        mesh_union = shapely.union_all(shapely.polygons(
            mesh['vertices'][mesh['triangles']] * 1000.))
    if not mesh_union.covers(refined):
        raise ValueError('Refined region is not fully mesh-covered')
    baseline_area = AREA.geodesic_area(original, 3347)
    refined_area = AREA.geodesic_area(refined, 3347)
    final_path = output / 'refined_land.wkb'
    write_geometry(final_path, refined)
    props = dict(record['properties'])
    props.update(full_region_area_km2=refined_area,
        mesh_covered_area_km2=refined_area,
        mask_refinement='GSHHG plus official CanVec 50k/250k/1m water',
        gshhg_baseline_area_km2=baseline_area,
        additional_canvec_water_km2=baseline_area - refined_area,
        normalized_wkb_sha256=hashlib.sha256(shapely.to_wkb(
            shapely.normalize(refined))).hexdigest(),
        area_domain='Official administrative footprint intersected with '
            'GSHHG h L1-L4 land, additionally excluding available official '
            'CanVec 1m water and 50k/250k water above0.0001square degrees, '
            'with GSHHG L3 lake islands preserved.')
    report = dict(passed=True, prepared_utc=datetime.now(
        timezone.utc).isoformat(), region_id=key, properties=props,
        configuration=configuration, sources=[dict(layer=s['layer'],
            manifest_path=str(s['folder'] / 'download_manifest.json'),
            manifest_sha256=s['manifest_sha256'],
            source_count=s['manifest']['count']) for s in sources],
        protected_islands_sha256=digest(islands_path),
        source_page_precision_audits=page_audits,
        overlay_precision_audit=precision, baseline_area_km2=baseline_area,
        refined_area_km2=refined_area,
        rounding_baseline_area_change_m2=abs(domain.area - original.area),
        final_outside_baseline_area_m2=extra,
        final_outside_baseline_area_tolerance_m2=allowance,
        final_exact_mesh_coverage=True, refined_land_sha256=digest(final_path),
        no_area_rescaling=True, no_census_target_tuning=True)
    write_json(output / 'refinement_report.json', report)
    print('Refined region passed', key, refined_area,
          'removed water', baseline_area - refined_area, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-baselines', action='store_true')
    parser.add_argument('--region', choices=REGIONS)
    args = parser.parse_args()
    if args.prepare_baselines:
        prepare_baselines()
    if args.region:
        refine_region(args.region)


if __name__ == '__main__':
    main()
