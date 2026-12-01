"""Compare or adopt an audited official Canadian mapped-water refinement."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

import shapefile
import shapely
from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('prep',
                                             HERE / 'prepare_boundaries.py')
PREP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREP)
GRID = .001
CACHE = HERE / 'precision_repair/local_water_checkpoint.json'


def polygonal(geometry, stage, precision):
    if geometry.geom_type == 'Polygon' and geometry.area > 0.:
        return geometry
    if geometry.geom_type == 'MultiPolygon' and geometry.is_valid:
        if all(part.area > 0. for part in shapely.get_parts(geometry)):
            return geometry
    pending, pieces = [geometry], []
    counts = precision.setdefault('discarded_nonareal_components', {})
    while pending:
        part = pending.pop()
        if part.is_empty:
            continue
        if part.geom_type in ['GeometryCollection', 'MultiPolygon',
                              'MultiLineString', 'MultiPoint']:
            pending.extend(shapely.get_parts(part))
        elif part.geom_type == 'Polygon' and part.area > 0.:
            pieces.append(part)
        else:
            key = stage + ':' + part.geom_type
            counts[key] = counts.get(key, 0) + 1
            if part.area != 0.:
                raise ValueError('Discarded overlay component has area')
    precision['discarded_nonareal_area_m2'] = 0.
    if not pieces:
        return shapely.Polygon()
    return shapely.union_all(pieces)


def source_signature(domains):
    records = []
    for raw in sorted((HERE / 'raw').glob('canvec_water_*')):
        path = raw / 'download_manifest.json'
        manifest = PREP.read_json(path)
        for page in manifest['pages']:
            if PREP.file_hash(raw / page['file']) != page['sha256']:
                raise ValueError('Committed water page fingerprint changed')
        records.append(dict(path=str(path.relative_to(HERE)),
                            sha256=PREP.file_hash(path)))
    value = dict(sources=records, grid_size_m=GRID, cache_version=3,
        domains={key: hashlib.sha256(shapely.to_wkb(value)).hexdigest()
                 for key, value in domains.items()})
    encoded = json.dumps(value, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def finish_water(domains, unions, precision):
    project = Transformer.from_crs(4326, 3347, always_xy=True)
    island_path = HERE / 'raw/GSHHS_shp/h/GSHHS_h_L3.shp'
    with shapefile.Reader(str(island_path)) as reader:
        islands = [transform(project.transform, shape(item.__geo_interface__))
                   for item in reader.iterShapes(bbox=(-121, 42, -50, 62))]
    islands = polygonal(shapely.union_all(shapely.set_precision(islands, GRID),
        grid_size=GRID), 'island_union', precision)
    refined = {}
    for key, domain in domains.items():
        protected = polygonal(shapely.intersection(islands, domain,
            grid_size=GRID), 'island_clip', precision)
        water = polygonal(shapely.difference(unions[key], protected,
            grid_size=GRID), 'island_difference', precision)
        refined[key] = PREP.clean_geometry(polygonal(shapely.difference(
            domain, water, grid_size=GRID), 'final_difference', precision))
        print('Completed local water mask', key, flush=True)
    return refined


def regional_water(domains):
    signature = source_signature(domains)
    if CACHE.exists():
        state = PREP.read_json(CACHE)
        if state['source_signature'] == signature:
            unions = {}
            for key, record in state['water_files'].items():
                path = HERE / record['path']
                if PREP.file_hash(path) != record['sha256']:
                    raise ValueError('Water union checkpoint changed')
                geometry = shapely.from_wkb(path.read_bytes())
                unions[key] = shapely.set_precision(geometry, GRID)
                if not unions[key].is_valid:
                    raise ValueError('Invalid cached local water union')
            precision = state['precision']
            precision['cached_unions_reused'] = True
            print('Reused verified local water union checkpoints', flush=True)
            refined = finish_water(domains, unions, precision)
            return (refined, state['collapsed'], state['repairs'],
                    state['sources'], precision)

    chunks = {key: [] for key in domains}
    collapsed, repairs, sources = [], [], []
    precision = dict(grid_size_m=GRID,
        maximum_coordinate_displacement_m=GRID / 2 ** .5,
        source_absolute_area_change_sum_m2=0.,
        source_maximum_area_change_m2=0., source_perimeter_sum_m=0.,
        source_polygon_count=0, precision_collapsed_polygon_count=0,
        precision_collapsed_positive_area_m2=0., precision_collapses=[],
        source_polygon_parts_before=0, source_polygon_parts_after=0,
        source_holes_before=0, source_holes_after=0)
    for domain in domains.values():
        shapely.prepare(domain)

    for raw in sorted((HERE / 'raw').glob('canvec_water_*')):
        manifest_path = raw / 'download_manifest.json'
        if not manifest_path.exists():
            raise ValueError(f'Incomplete water source: {raw}')
        manifest = json.loads(manifest_path.read_text())
        sources.append(dict(path=str(manifest_path.relative_to(HERE)),
                            sha256=PREP.file_hash(manifest_path),
                            manifest=manifest))

        for page in manifest['pages']:
            path = raw / page['file']
            if PREP.file_hash(path) != page['sha256']:
                raise ValueError(f'Water source changed: {path}')
            features = json.loads(path.read_text())['features']
            pieces = []
            for feature in features:
                geometry = shape(feature['geometry'])
                properties = dict(feature['properties'], source=raw.name)
                if geometry.is_empty or geometry.area == 0.:
                    collapsed.append(properties)
                    continue
                fixed = polygonal(shapely.make_valid(geometry)
                    if not geometry.is_valid else geometry,
                    'source_validity', precision)
                if not geometry.is_valid:
                    repairs.append(dict(source=raw.name,
                        objectid=properties['OBJECTID'],
                        before_area_m2=geometry.area,
                        after_area_m2=fixed.area,
                        absolute_area_change_m2=abs(fixed.area
                                                   - geometry.area)))
                rounded = polygonal(shapely.set_precision(fixed,
                    grid_size=GRID), 'precision_output', precision)
                before_parts = shapely.get_parts(fixed)
                after_parts = shapely.get_parts(rounded)
                precision['source_polygon_parts_before'] += len(before_parts)
                precision['source_polygon_parts_after'] += len(after_parts)
                precision['source_holes_before'] += int(PREP.np.sum(
                    shapely.get_num_interior_rings(before_parts)))
                precision['source_holes_after'] += int(PREP.np.sum(
                    shapely.get_num_interior_rings(after_parts)))
                part_outputs = ([rounded] if len(before_parts) == 1 else
                    shapely.set_precision(before_parts, grid_size=GRID))
                for index, (part, output) in enumerate(zip(before_parts,
                                                          part_outputs)):
                    if part.area > 0. and output.is_empty:
                        precision['precision_collapsed_positive_area_m2'] += (
                            part.area)
                        precision['precision_collapses'].append(dict(
                            source=raw.name,
                            objectid=properties['OBJECTID'], part=index,
                            before_area_m2=part.area, after_area_m2=0.))
                difference = abs(rounded.area - fixed.area)
                precision['source_absolute_area_change_sum_m2'] += difference
                precision['source_maximum_area_change_m2'] = max(
                    precision['source_maximum_area_change_m2'], difference)
                precision['source_perimeter_sum_m'] += fixed.length
                precision['source_polygon_count'] += 1
                if rounded.is_empty:
                    precision['precision_collapsed_polygon_count'] += 1
                    collapsed.append(properties)
                    continue
                pieces.append(rounded)

            for key, domain in domains.items():
                selected = [geometry for geometry, keep in zip(pieces,
                    shapely.intersects(domain, pieces)) if keep]
                if selected:
                    page_water = shapely.union_all(selected, grid_size=GRID)
                    clipped = shapely.intersection(page_water, domain,
                                                    grid_size=GRID)
                    chunks[key].append(polygonal(clipped, 'water_clip',
                                                  precision))
        print('Clipped verified water source', raw.name, flush=True)
    unions, water_files = {}, {}
    for key, domain in domains.items():
        unions[key] = polygonal(shapely.union_all(chunks[key], grid_size=GRID),
                                 'water_union', precision)
        if not unions[key].is_valid or unions[key].is_empty:
            raise ValueError('Invalid or empty local water union')
        path = CACHE.parent / f'local_water_{key}.wkb'
        path.write_bytes(shapely.to_wkb(unions[key]))
        water_files[key] = dict(path=str(path.relative_to(HERE)),
                                sha256=PREP.file_hash(path))
        print('Cached valid polygonal water union', key, flush=True)

    precision['first_order_boundary_tube_estimate_m2'] = (
        GRID / 2 ** .5 * precision['source_perimeter_sum_m']
        + PREP.np.pi * GRID ** 2 * precision['source_polygon_count'])
    precision['cached_unions_reused'] = False
    PREP.write_json(CACHE, dict(source_signature=signature,
        water_files=water_files, precision=precision, collapsed=collapsed,
        repairs=repairs, sources=sources))
    refined = finish_water(domains, unions, precision)
    return refined, collapsed, repairs, sources, precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adopt', action='store_true')
    args = parser.parse_args()
    CACHE.parent.mkdir(parents=True, exist_ok=True)

    baseline = HERE / 'Canada_gshhg_regions.geojson'
    if not baseline.exists():
        baseline.write_bytes((HERE / 'Canada_regions.geojson').read_bytes())
    features = json.loads(baseline.read_text())[
        'features']
    domains, rounding = {}, []
    for feature in features:
        key = feature['properties']['region_id']
        original = shape(feature['geometry'])
        domains[key] = shapely.set_precision(original, grid_size=GRID)
        rounding.append(dict(region_id=key,
            before_projected_area_m2=original.area,
            after_projected_area_m2=domains[key].area,
            absolute_area_change_m2=abs(original.area - domains[key].area),
            before_physical_area_km2=PREP.physical_area(original, 3347),
            after_physical_area_km2=PREP.physical_area(domains[key], 3347)))
    refined, collapsed, repairs, sources, precision = regional_water(domains)
    precision['regional_baseline_rounding'] = rounding
    administrative = json.loads((HERE / 'raw/canada_statcan_2021_cbf.geojson')
                                .read_text())['features']
    region_union = shapely.union_all(list(domains.values()), grid_size=GRID)
    final_union = shapely.union_all(list(refined.values()), grid_size=GRID)
    rows = []
    for original in administrative:
        props = original['properties']
        footprint = shape(original['geometry'])
        footprint = polygonal(shapely.make_valid(footprint)
            if not footprint.is_valid else footprint,
            'province_source_validity', precision)
        footprint = polygonal(shapely.set_precision(footprint, grid_size=GRID),
                               'province_precision_output', precision)
        current = polygonal(shapely.intersection(footprint, region_union,
            grid_size=GRID), 'province_baseline_clip', precision)
        combined = PREP.clean_geometry(polygonal(shapely.intersection(
            footprint, final_union, grid_size=GRID), 'province_final_clip',
            precision))
        current_area = PREP.physical_area(current, 3347)
        combined_area = PREP.physical_area(combined, 3347)
        row = dict(province=props['PRENAME'], code=props['PRUID'],
            census_land_area_km2=props['LANDAREA'],
            gshhg_mapped_land_km2=current_area,
            combined_mapped_land_km2=combined_area,
            additional_removed_water_km2=current_area - combined_area,
            residual_km2=combined_area - props['LANDAREA'],
            residual_fraction=combined_area / props['LANDAREA'] - 1.)
        rows.append(row)
        print(json.dumps(row), flush=True)

    candidates = []
    for feature in features:
        key = feature['properties']['region_id']
        combined = refined[key]
        props = dict(feature['properties'])
        props['full_region_area_km2'] = PREP.physical_area(combined, 3347)
        props['mesh_covered_area_km2'] = props['full_region_area_km2']
        props['area_domain'] += ('; additionally excluding official CanVec '
            '1:1m water and available 1:50k/1:250k water polygons above '
            '0.0001 square degrees in the source CRS, with GSHHG L3 lake '
            'islands kept')
        candidates.append(dict(type='Feature', properties=props,
                                geometry=mapping(combined)))
    PREP.write_json(HERE / 'Canada_water_candidate.geojson',
                    PREP.feature_collection(candidates, 3347))
    report = dict(prepared_utc=datetime.now(timezone.utc).isoformat(),
        provinces=rows, regions=[f['properties'] for f in candidates],
        collapsed_polygons=collapsed, polygon_repairs=repairs,
        sources=sources, baseline_sha256=PREP.file_hash(baseline),
        precision=precision,
        overlay_method='1 mm fixed-precision overlays; water polygons '
                       'clipped to each requested baseline domain before '
                       'union; GSHHG lake islands protected locally.',
        generator_sha256=PREP.file_hash(Path(__file__)),
        current_final_geometries_unchanged=not args.adopt,
        residual_definition='Difference from Census LANDAREA is reported, '
                            'never removed by rescaling the polygon area.',
        census_land_area_reference='https://www12.statcan.gc.ca/'
            'census-recensement/2021/ref/dict/98-301-x2021001-eng.pdf',
        limitations='CanVec static REST layers vary in detailed coverage. '
            'The 50k/250k query excludes source polygons at or below '
            '0.0001 square degrees (roughly 0.6-0.9 square km here). '
            'The 1m layer has no area filter. All queries use 20 m maximum '
            'allowable offset in EPSG:3347. GSHHG lake islands are retained; '
            'smaller islands absent from both source masks can be lost. '
            'Remaining water omissions, shoreline differences and dated '
            'mapping mean this remains a defined mapped-land domain.')
    PREP.write_json(HERE / 'canada_water_mask_audit.json', report)
    if args.adopt:
        PREP.write_json(HERE / 'Canada_regions.geojson',
                        PREP.feature_collection(candidates, 3347))
        update_manifest(report, candidates)


def update_manifest(report, candidates):
    path = HERE / 'regions_manifest.json'
    manifest = json.loads(path.read_text())
    lookup = {f['properties']['region_id']: f for f in candidates}
    baseline = json.loads((HERE / 'Canada_gshhg_regions.geojson').read_text())
    baseline_areas = {f['properties']['region_id']: f['properties'][
        'full_region_area_km2'] for f in baseline['features']}
    for row in manifest['coverage']:
        row['gshhg_base_land_area_km2'] = row['full_region_area_km2']
        row['additional_canvec_water_area_km2'] = 0.
        if row['country'] != 'Canada':
            continue
        feature = lookup[row['region_id']]
        full = feature['properties']['full_region_area_km2']
        previous = baseline_areas[row['region_id']]
        row.update(full_region_area_km2=full, mesh_covered_area_km2=full,
            gshhg_base_land_area_km2=previous,
            mesh_uncovered_area_km2=0., mesh_covered_fraction=1.,
            projected_full_area_km2=shape(feature['geometry']).area / 1e6,
            additional_canvec_water_area_km2=previous - full,
            total_masked_area_km2=row['official_footprint_area_km2'] - full)

    manifest['files']['Canada']['sha256'] = PREP.file_hash(
        HERE / 'Canada_regions.geojson')
    manifest['canadian_water_refinement'] = dict(
        report='canada_water_mask_audit.json',
        report_sha256=PREP.file_hash(HERE / 'canada_water_mask_audit.json'),
        generator='audit_canada_water.py',
        generator_sha256=PREP.file_hash(Path(__file__)),
        full_region_areas_km2={key: value['properties'][
            'full_region_area_km2'] for key, value in lookup.items()},
        source_manifests=[dict(path=source['path'], sha256=source['sha256'])
                          for source in report['sources']],
        precision=report['precision'], overlay_method=report['overlay_method'],
        limitations=report['limitations'])
    manifest['coverage_water_columns'] = (
        'The masked_coastal_area and masked_inland_water_area columns '
        'describe the GSHHG base mask. additional_canvec_water_area is '
        'the further non-overlapping removal of mapped CanVec water, '
        'which may include coastal and inland water. Their sum is '
        'total_masked_area. Physical denominators use the final polygons.')
    manifest['preparation_decisions'] = PREP.PREPARATION_DECISIONS + [dict(
        timestamp=report['prepared_utc'],
        question='How should substantial Canadian mapped-water gaps be '
                 'reduced without forcing agreement with LANDAREA?',
        evidence='Per-province comparison with Census land area showed '
                 'GSHHG-only excesses concentrated in NL, MB, SK and AB.',
        decision='Add verified official CanVec 1m water plus available '
                 '50k/250k mapped-water polygons above the stated filter, '
                 'while keeping GSHHG lake islands.',
        outcome='Adopt geometrically validated masked polygons, retain '
                'raw inputs and report remaining area differences.')]
    manifest['refined_utc'] = report['prepared_utc']
    PREP.write_json(path, manifest)

    with (HERE / 'mesh_coverage.csv').open('w') as stream:
        writer = csv.DictWriter(stream,
                                fieldnames=list(manifest['coverage'][0]))
        writer.writeheader()
        writer.writerows(manifest['coverage'])


if __name__ == '__main__':
    main()
