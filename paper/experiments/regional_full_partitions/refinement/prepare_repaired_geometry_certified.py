"""Resume new Canadian geometry with an audited area-preserving CDT repair."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import shapely
from shapely.geometry import mapping

import prepare_refined_canada_geometry as wrapper
import triangulation_repair as repair


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'experiments/regional_area_experiments'
sys.path.insert(0, str(OLD))
import region_geometry as geometry
import canada_coverage


REGION = None
SOURCE_REPORT = None
RESUME_AUDIT = {}


def digest(path):
    return wrapper.digest(path)


def normalized_hash(polygon):
    normalized = shapely.to_wkb(shapely.normalize(polygon))
    return hashlib.sha256(normalized).hexdigest()



def certified_simplification(original, initial_m):
    """Reuse source validity only for an exactly bound passed land mask."""
    expected = SOURCE_REPORT['properties']['normalized_wkb_sha256']
    if normalized_hash(original) != expected or original.area <= 0.:
        raise ValueError('Validated source mask differs from simplifier input')
    source = HERE / 'work' / REGION / 'refinement_report.json'
    RESUME_AUDIT.update(source_validity_checkpoint_reused=True,
        source_validity_report_sha256=digest(source),
        source_normalized_wkb_sha256=expected)
    counts = geometry.topology_counts(original)
    original_area = original.area
    original_vertices = int(shapely.get_num_coordinates(original))
    history, tolerance = [], initial_m
    for _ in range(15):
        started = perf_counter()
        candidate = shapely.coverage_simplify(original, tolerance)
        valid = bool(candidate.is_valid)
        preserved = geometry.topology_counts(candidate) == counts
        row = dict(method=canada_coverage.METHOD, tolerance_m=tolerance,
            tolerance_meaning=canada_coverage.TOLERANCE_MEANING,
            valid=valid, topology_preserved=preserved,
            original_vertices=original_vertices,
            candidate_vertices=int(shapely.get_num_coordinates(candidate)))
        if valid and preserved:
            difference, grid, error = geometry.comparison_area(
                original, candidate)
            fraction = (difference + error) / original_area
            row.update(symmetric_difference_fraction=float(fraction),
                comparison_precision_grid_m=grid,
                comparison_rounding_area_allowance_m2=error)
        else:
            fraction = float('inf')
            row['reason'] = 'Validity or positive component/hole counts failed'
        accepted = fraction <= geometry.SIMPLIFY_TOLERANCE
        row.update(accepted=accepted, seconds=perf_counter() - started)
        history.append(row)
        print('Canada coverage simplification', row, flush=True)
        if accepted:
            return candidate, history
        tolerance /= 2
    history.append(dict(method='Original polygon fallback', tolerance_m=0.,
        symmetric_difference_fraction=0., topology_preserved=True,
        valid=True, accepted=True))
    return original, history


def clip_region(region, region_number, triangles, tree):
    candidates = tree.query(region, predicate='intersects')
    vertices, parent_ids = [], []
    source_area, triangle_area, count = 0., 0., 0

    for position in range(len(candidates)):
        parent = candidates[position]
        intersection = region.intersection(triangles[parent])
        pieces = geometry.polygon_parts(intersection)
        for piece in pieces:
            result = repair.triangulate_polygon(piece)
            faces = geometry.polygon_parts(result)
            produced = sum(face.area for face in faces)
            if not faces or not np.isclose(produced, piece.area,
                                           rtol=2e-8, atol=1e-18):
                raise ValueError('Repaired triangulation changed area')
            coordinates = [np.asarray(face.exterior.coords) for face in faces]
            if (any(value.shape != (4, 2) for value in coordinates)
                    or any(face.area <= 0. for face in faces)):
                raise ValueError('Repaired output is not positive triangles')
            vertices.append(np.array(coordinates)[:, :3])
            parent_ids.append(np.full(len(faces), parent, dtype=np.int32))
            source_area += piece.area
            triangle_area += produced
            count += 1
        if position % 25 == 0:
            print(REGION, 'triangulated parent', position, len(candidates),
                  flush=True)
    vertices, parents = np.concatenate(vertices), np.concatenate(parent_ids)
    region_ids = np.full(len(vertices), region_number, dtype=np.int32)
    report = dict(candidates=len(candidates), clipped_polygons=count,
        integration_triangles=len(vertices),
        clipped_native_area_km2=source_area,
        triangulated_native_area_km2=triangle_area,
        relative_triangulation_area_error=abs(triangle_area / source_area - 1),
        triangulation_repair_module_sha256=digest(Path(repair.__file__)),
        repaired_clipped_pieces=len(repair.REPAIRS),
        successful_prefix_reused=0)
    return vertices, parents, region_ids, report


def main():
    global REGION, SOURCE_REPORT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region', required=True,
                        choices=['quebec', 'canadas_north'])
    args = parser.parse_args()
    REGION = args.region
    source = HERE / 'work' / REGION
    report = json.loads((source / 'refinement_report.json').read_text())
    SOURCE_REPORT = report
    path = source / 'refined_land.wkb'
    if not report['passed'] or digest(path) != report['refined_land_sha256']:
        raise ValueError('Refined region source has not passed')
    order = json.loads((HERE.parent / 'reuse_map.json').read_text())[
        'new_region_order']['Canada']
    feature = dict(type='Feature', properties=report['properties'],
                   geometry=mapping(shapely.from_wkb(path.read_bytes())))
    crs = dict(type='name', properties=dict(name='EPSG:3347'))
    repair.OUTPUT = HERE / 'triangulation_repair' / REGION / 'production'
    geometry.clip_region = clip_region
    canada_coverage.simplify_region = certified_simplification
    wrapper.worker((order.index(REGION), feature, crs))
    output = HERE / 'geometry_work/Canada' / REGION / 'cache/Canada'
    path = output / 'geometry_report.json'
    result = json.loads(path.read_text())
    metadata = dict(module_path=str(Path(repair.__file__)),
        module_sha256=digest(Path(repair.__file__)),
        entry_point_sha256=digest(Path(__file__)),
        records=repair.REPAIRS, resume=RESUME_AUDIT,
        frozen_old_geometry_source_changed=False,
        positive_polygons_dropped=False)
    wrapper.write_json(output / 'triangulation_repair_audit.json', metadata)
    result['triangulation_repair'] = metadata
    result['scalar_geometry_configuration']['triangulation_repair'] = dict(
        module_sha256=metadata['module_sha256'],
        entry_point_sha256=metadata['entry_point_sha256'])
    wrapper.write_json(path, result)


if __name__ == '__main__':
    main()
