"""Prepare four new Canadian masks and inherit two exact existing domains."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import mapping, shape

from audit_mesh_coverage import (CANADA_GROUPS, OLD, ROOT, load_country,
                                 valid_polygonal, write_json)
from common_land import common_mask, polygonal, GRID


HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry_hash(geometry):
    normalized = shapely.to_wkb(shapely.normalize(geometry))
    return hashlib.sha256(normalized).hexdigest()


def cached_common_mask():
    folder = HERE / 'mask_cache/Canada'
    metadata = json.loads((folder / 'manifest.json').read_text())
    if metadata['crs'] != 'EPSG:3347' or metadata['precision_grid_m'] != GRID:
        raise ValueError('Cached Canadian mask settings differ')
    for record in metadata['source_records']:
        if digest(Path(record['path'])) != record['sha256']:
            raise ValueError('Cached Canadian mask source changed')

    geometries = [shapely.from_wkb((folder / f'{key}.wkb').read_bytes())
                  for key in ['coast', 'water']]
    if any(not item.is_valid or item.is_empty for item in geometries):
        raise ValueError('Cached Canadian common mask is invalid')
    metadata['resumed_cached_unions'] = {
        key: digest(folder / f'{key}.wkb') for key in ['coast', 'water']}
    return *geometries, metadata


def polygonal_intersection(first, second):
    clipped = shapely.intersection(first, second, grid_size=GRID)
    geometry = polygonal(clipped)
    pending, discarded = [clipped], {}
    while pending:
        item = pending.pop()
        if item.is_empty or item.geom_type == 'Polygon':
            continue
        if hasattr(item, 'geoms'):
            pending.extend(item.geoms)
        else:
            if item.area != 0.:
                raise ValueError('A discarded component has positive area')
            discarded[item.geom_type] = discarded.get(item.geom_type, 0) + 1

    if clipped.area != geometry.area:
        relative = abs(clipped.area - geometry.area) / max(1., clipped.area)
        if relative > 1e-14:
            raise ValueError('Polygon extraction changed positive area')
    return geometry, dict(input_type=clipped.geom_type,
        input_area_m2=clipped.area, polygonal_area_m2=geometry.area,
        positive_polygon_components=len(shapely.get_parts(geometry)),
        discarded_zero_area_components=discarded)


def main():
    coverage = json.loads((HERE / 'coverage_audit/'
                           'Canada_official_coverage.json').read_text())
    if not coverage['all_footprints_fully_mesh_covered']:
        raise ValueError('Canadian coverage gate has not passed')
    for record in coverage['source_files']:
        if digest(Path(record['path'])) != record['sha256']:
            raise ValueError('Canadian official source changed after coverage')
    spec = importlib.util.spec_from_file_location('canada_area',
                                                 OLD / 'area_utils.py')
    area = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(area)
    rows, _, source_records = load_country('Canada')
    members = {code: (name, valid_polygonal(geometry))
               for code, name, geometry in rows}
    inherited_file = OLD / 'Canada_regions.geojson'
    inherited = {f['properties']['region_id']: f for f in
                 json.loads(inherited_file.read_text())['features']}
    reuse = json.loads((HERE / 'reuse_map.json').read_text())
    reuse_rows = {r['region_id']: r for r in reuse['inherited']['Canada']}
    official = {}
    for key, (name, codes) in CANADA_GROUPS.items():
        if key not in inherited:
            official[key] = polygonal(shapely.union_all(
                shapely.set_precision([members[c][1] for c in codes], GRID),
                grid_size=GRID))
    cache = HERE / 'mask_cache/Canada/manifest.json'
    if cache.exists():
        coast, water, mask_metadata = cached_common_mask()
        print('Reusing completed verified common mask caches', flush=True)
    else:
        coast, water, mask_metadata = common_mask(list(official.values()),
                                                  'Canada', 3347)
    with np.load(ROOT / 'mesh/Canada/mesh.npz') as mesh:
        mesh_union = shapely.union_all(shapely.polygons(
            mesh['vertices'][mesh['triangles']] * 1000.))
    shapely.prepare(mesh_union)

    all_features, new_features, records, overlay_audits = [], [], [], {}
    for key, (name, codes) in CANADA_GROUPS.items():
        if key in inherited:
            feature = json.loads(json.dumps(inherited[key]))
            props = feature['properties']
            geometry = shape(feature['geometry'])
            actual_hash = geometry_hash(geometry)
            if actual_hash != reuse_rows[key]['normalized_wkb_sha256']:
                raise ValueError('Inherited Canadian domain changed')
            props.update(inherited_domain=True, reuse_region_id=key,
                reuse_column=reuse_rows[key]['old_region_index'],
                normalized_wkb_sha256=actual_hash,
                mask_refinement='GSHHG plus documented CanVec water union')
        else:
            clipped, overlay_audits[key] = polygonal_intersection(
                official[key], coast)
            geometry = polygonal(shapely.difference(clipped, water,
                                                     grid_size=GRID))
            if geometry.is_empty or not geometry.is_valid:
                raise ValueError('Invalid final Canadian mapped-land mask')
            physical_area = area.geodesic_area(geometry, 3347)
            props = dict(country='Canada', region_id=key, region=name,
                source_codes=codes,
                member_provinces=[members[c][0] for c in codes],
                geometry_units='m',
                source_title='2021 Census Cartographic Boundary Files',
                area_domain=mask_metadata['definition'],
                mask_refinement='GSHHG high-resolution L1-L4',
                full_region_area_km2=physical_area,
                mesh_covered_area_km2=physical_area,
                mesh_covered_fraction=1., inherited_domain=False,
                normalized_wkb_sha256=geometry_hash(geometry))
            feature = dict(type='Feature', properties=props,
                            geometry=mapping(geometry))
            new_features.append(feature)
        if not mesh_union.covers(geometry):
            raise ValueError('Final Canadian land mask is not fully supported')
        all_features.append(feature)
        records.append(dict(region_id=key, region=props['region'],
            source_codes=codes, inherited=key in inherited,
            physical_area_km2=props['full_region_area_km2'],
            exact_mesh_coverage=True,
            normalized_wkb_sha256=props['normalized_wkb_sha256'],
            polygon_components=len(shapely.get_parts(geometry)),
            coordinates=int(shapely.get_num_coordinates(geometry))))
        print(key, records[-1], flush=True)
    crs = dict(type='name', properties=dict(name='EPSG:3347'))
    for name, features in [('Canada_all_regions.geojson', all_features),
                           ('Canada_regions.geojson', new_features)]:
        write_json(HERE / 'boundaries' / name,
                   dict(type='FeatureCollection', crs=crs, features=features))
    report = dict(prepared_utc=datetime.now(timezone.utc).isoformat(),
        country='Canada', full_region_count=6, new_region_count=4,
        regions=records, sources=source_records, common_mask=mask_metadata,
        intermediate_polygon_extraction=overlay_audits,
        inherited_domains_geometrically_identical=True,
        full_official_footprints_fully_mesh_covered=True,
        sources_or_mesh_or_posteriors_modified=False,
        domain_statement='All six regions use the GSHHG mapped-land '
            'hierarchy. Atlantic and Prairies additionally use their '
            'documented CanVec water refinements. The other four use '
            'GSHHG only; this region-specific detail is explicit and '
            'does not imply a uniform exhaustive dry-land inventory.',
        northern_definition='Canada’s North comprises Yukon, Northwest '
            'Territories and Nunavut by political boundaries, matching '
            'CCCR2019 Figure1.1; it is distinct from north of60degrees N.')
    write_json(HERE / 'boundaries/Canada_boundary_manifest.json', report)


if __name__ == '__main__':
    main()
