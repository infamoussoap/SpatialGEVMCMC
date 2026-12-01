"""Prepare metropolitan-region masks without rebuilding inherited domains."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import mapping, shape

from audit_mesh_coverage import (FRANCE_CODES, OLD, ROOT, load_country,
                                 valid_polygonal, write_json)


HERE = Path(__file__).resolve().parent
IDS = dict(zip(FRANCE_CODES, ['ile_de_france', 'centre_val_de_loire',
    'bourgogne_franche_comte', 'normandie', 'hauts_de_france', 'grand_est',
    'pays_de_la_loire', 'bretagne', 'nouvelle_aquitaine', 'occitanie',
    'auvergne_rhone_alpes', 'provence_alpes_cote_d_azur', 'corse']))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def geometry_hash(geometry):
    return hashlib.sha256(shapely.to_wkb(shapely.normalize(geometry))).hexdigest()


def main():
    old = load_module('old_mask_prep', OLD / 'prepare_boundaries.py')
    area = load_module('partition_ring_area', OLD / 'area_utils.py')
    rows, _, source_records = load_country('France')
    originals = []
    for code, name, geometry in sorted(rows):
        geometry = valid_polygonal(geometry)
        props = dict(country='France', region_id=IDS[code], region=name,
            source_codes=[code], geometry_units='m',
            source_title='Régions administratives au 1er janvier 2025')
        originals.append(dict(type='Feature', properties=props,
                               geometry=mapping(geometry)))

    hydrography = {level: OLD / 'raw/GSHHS_shp/h' /
                  f'GSHHS_h_L{level}.shp' for level in [1, 2, 3, 4]}
    water, coast, counts = old.land_and_water(originals, 'France', hydrography)
    inherited_file = OLD / 'France_regions.geojson'
    inherited = {f['properties']['region_id']: f for f in
                 json.loads(inherited_file.read_text())['features']}
    reuse = json.loads((HERE / 'reuse_map.json').read_text())
    reuse_rows = {r['region_id']: r for r in reuse['inherited']['France']}
    with np.load(ROOT / 'mesh/France/mesh.npz') as mesh:
        mesh_union = shapely.union_all(shapely.polygons(
            mesh['vertices'][mesh['triangles']] * 1000.))
    shapely.prepare(mesh_union)

    all_features, new_features, records = [], [], []
    for original in originals:
        props = dict(original['properties'])
        key = props['region_id']
        if key in inherited:
            feature = json.loads(json.dumps(inherited[key]))
            props = feature['properties']
            geometry = shape(feature['geometry'])
            actual_hash = geometry_hash(geometry)
            if actual_hash != reuse_rows[key]['normalized_wkb_sha256']:
                raise ValueError('Inherited French domain changed')
            props.update(inherited_domain=True,
                reuse_region_id=key, reuse_column=reuse_rows[key][
                    'old_region_index'], normalized_wkb_sha256=actual_hash)
        else:
            geometry = valid_polygonal(shape(original['geometry'])
                .intersection(coast).difference(water))
            physical_area = area.geodesic_area(geometry, 2154)
            props.update(area_domain='Official metropolitan administrative '
                'footprint intersected with GSHHG high-resolution L1 land, '
                'excluding L2 lakes, restoring L3 islands and removing '
                'L4 ponds; a mapped-land representation.',
                full_region_area_km2=physical_area,
                mesh_covered_area_km2=physical_area,
                mesh_covered_fraction=1., inherited_domain=False,
                normalized_wkb_sha256=geometry_hash(geometry))
            feature = dict(type='Feature', properties=props,
                            geometry=mapping(geometry))
            new_features.append(feature)
        if not mesh_union.covers(geometry):
            raise ValueError('Final French land mask is not fully supported')
        all_features.append(feature)
        records.append(dict(region_id=key, region=props['region'],
            source_codes=props['source_codes'], inherited=key in inherited,
            physical_area_km2=props['full_region_area_km2'],
            exact_mesh_coverage=True,
            normalized_wkb_sha256=props['normalized_wkb_sha256'],
            polygon_components=len(shapely.get_parts(geometry)),
            coordinates=int(shapely.get_num_coordinates(geometry))))
        print(key, records[-1], flush=True)

    crs = dict(type='name', properties=dict(name='EPSG:2154'))
    for name, features in [('France_all_regions.geojson', all_features),
                           ('France_regions.geojson', new_features)]:
        write_json(HERE / 'boundaries' / name,
                   dict(type='FeatureCollection', crs=crs, features=features))
    report = dict(prepared_utc=datetime.now(timezone.utc).isoformat(),
        country='France', full_region_count=13, new_region_count=11,
        regions=records, sources=source_records,
        shared_mask_source='GSHHG2.3.7 high-resolution L1-L4',
        selected_mask_polygons=counts,
        inherited_domains_geometrically_identical=True,
        full_official_footprints_fully_mesh_covered=True,
        sources_or_mesh_or_posteriors_modified=False,
        limitations='The dated GSHHG mapped lake inventory is incomplete '
                    'for small water bodies; the saved polygon is the '
                    'defined integration domain. No station weighting '
                    'or unsupported-area truncation is used.')
    write_json(HERE / 'boundaries/France_boundary_manifest.json', report)


if __name__ == '__main__':
    main()
