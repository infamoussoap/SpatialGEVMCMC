"""Freeze the six Canadian mapped-land domains after four water refinements."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import shapely
from shapely.geometry import mapping, shape


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OLD = BASE.parent / 'regional_area_experiments/boundaries'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, separators=(',', ':'), ensure_ascii=False)
        stream.write('\n')
    temporary.replace(path)


def main():
    reuse = json.loads((BASE / 'reuse_map.json').read_text())
    order = reuse['full_region_order']['Canada']
    new_order = reuse['new_region_order']['Canada']
    inherited = {f['properties']['region_id']: f for f in json.loads(
        (OLD / 'Canada_regions.geojson').read_text())['features']}
    expected = {r['region_id']: r for r in reuse['inherited']['Canada']}
    generators = {digest(HERE / name): str(HERE / name) for name in
                  ['refine_canada_land_nonzero.py']}
    features, reports, records = {}, {}, []
    for key in order:
        if key in new_order:
            path = HERE / 'work' / key / 'refinement_report.json'
            report = json.loads(path.read_text())
            geometry_path = path.parent / 'refined_land.wkb'
            if not report['passed'] or not report['final_exact_mesh_coverage']:
                raise ValueError('A Canadian refinement has not passed')
            if digest(geometry_path) != report['refined_land_sha256']:
                raise ValueError('Refined land geometry changed')
            geometry = shapely.from_wkb(geometry_path.read_bytes())
            if not geometry.is_valid or geometry.is_empty:
                raise ValueError('Invalid final Canadian region')
            props = report['properties']
            generator = report['configuration']['generator_sha256']
            if generator not in generators:
                raise ValueError('Refinement generator bytes changed')
            if hashlib.sha256(shapely.to_wkb(shapely.normalize(
                    geometry))).hexdigest() != props['normalized_wkb_sha256']:
                raise ValueError('Normalized refined geometry changed')
            features[key] = dict(type='Feature', properties=props,
                                  geometry=mapping(geometry))
            reports[key] = dict(path=str(path), sha256=digest(path),
                geometry_path=str(geometry_path),
                geometry_sha256=digest(geometry_path),
                actual_generator_path=generators[generator],
                actual_generator_sha256=generator)
        else:
            feature = inherited[key]
            geometry = shape(feature['geometry'])
            actual = hashlib.sha256(shapely.to_wkb(shapely.normalize(
                geometry))).hexdigest()
            if actual != expected[key]['normalized_wkb_sha256']:
                raise ValueError('Inherited detailed domain changed')
            feature['properties'].update(inherited_domain=True,
                normalized_wkb_sha256=actual,
                mask_refinement='Exact inherited GSHHG/CanVec mapped land')
            features[key] = feature
        props = features[key]['properties']
        records.append(dict(region_id=key, region=props['region'],
            source_codes=props['source_codes'], inherited=key not in new_order,
            physical_area_km2=props['full_region_area_km2'],
            normalized_wkb_sha256=props['normalized_wkb_sha256'],
            exact_mesh_coverage=True,
            polygon_components=len(shapely.get_parts(geometry)),
            coordinates=int(shapely.get_num_coordinates(geometry))))
    crs = dict(type='name', properties=dict(name='EPSG:3347'))
    files = {}
    for name, keys in [('Canada_regions.geojson', new_order),
                       ('Canada_all_regions.geojson', order)]:
        path = HERE / 'boundaries' / name
        write_json(path, dict(type='FeatureCollection', crs=crs,
                              features=[features[key] for key in keys]))
        files[name] = dict(path=str(path), sha256=digest(path))
    baseline_audit = BASE / 'coverage_audit/Canada_mapped_vs_census.json'
    census = {r['region_id']: r for r in json.loads(
        baseline_audit.read_text())['regions']}
    residuals = []
    for record in records:
        key = record['region_id']
        published = census[key]['census_land_area_km2']
        mapped = record['physical_area_km2']
        residuals.append(dict(region_id=key, region=record['region'],
            refined_mapped_land_km2=mapped,
            census_land_area_km2=published,
            gshhg_baseline_mapped_land_km2=census[key]['mapped_area_km2'],
            additional_canvec_removed_water_km2=(
                census[key]['mapped_area_km2'] - mapped),
            mapped_minus_census_km2=mapped - published,
            mapped_minus_census_percent=100. * (mapped / published - 1.),
            inherited_domain=record['inherited']))
    audit = dict(checked_utc=datetime.now(timezone.utc).isoformat(),
        regions=residuals, baseline_comparison_sha256=digest(baseline_audit),
        source_census_attribute='2021 official LANDAREA, km²',
        area_rescaling_applied=False, census_target_tuning=False,
        source_layer_scales={'7': '1:50,000', '23': '1:250,000',
                             '35': '1:1,000,000'},
        interpretation='The final saved GSHHG/CanVec mapped-land polygons '
            'define the area averages. Census land-area differences remain '
            'an honest audit of mask/source-definition limitations; no '
            'area adjustment is applied to match published attributes.')
    audit_path = HERE / 'coverage_audit/Canada_mapped_vs_census.json'
    write_json(audit_path, audit)
    manifest = dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        country='Canada', full_region_count=6, new_region_count=4,
        regions=records, boundary_files=files, refinements=reports,
        inherited_domains_geometrically_identical=True,
        full_official_footprints_fully_mesh_covered=True,
        final_mapped_land_exact_mesh_coverage=True,
        canonical_old_eight_domains_modified=False,
        posterior_draws_or_models_modified=False,
        area_rescaling_applied=False, census_target_tuning=False,
        source_layer_scales=audit['source_layer_scales'],
        mapped_vs_census_audit=dict(path=str(audit_path),
            sha256=digest(audit_path)),
        generator_sha256=digest(Path(__file__)),
        domain_statement='All six use the same GSHHG coast/lake hierarchy '
            'plus available official CanVec mapped-water polygons: '
            '1:1,000,000 water classes 725/726, and 1:50,000/1:250,000 '
            'water above '
            '0.0001 square degrees in their stored geographic CRS. GSHHG '
            'L3 lake islands are protected. Water-service geometries use '
            '20 m maximum offset; overlays use 1 mm native precision. '
            'Official administrative sources use 20 m generalization '
            'except Nunavut at 50 m. The dated inventory varies spatially '
            'and does not claim exhaustive contemporary dry-land '
            'equivalence.',
        northern_definition='Canada’s North is Yukon, Northwest '
            'Territories and Nunavut by political boundaries, matching '
            'CCCR2019 Figure 1.1; distinct from the north-of-60 geographic '
            'definition in Chapter 8.')
    write_json(HERE / 'boundaries/Canada_boundary_manifest.json', manifest)
    print('Refined Canadian six-region boundary files frozen', flush=True)
    for row in residuals:
        print(row['region_id'], row['refined_mapped_land_km2'],
              row['mapped_minus_census_percent'], flush=True)


if __name__ == '__main__':
    main()
