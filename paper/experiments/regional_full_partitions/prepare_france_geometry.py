"""Prepare new French reporting domains without touching frozen caches."""
import os
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '2'

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'regional_area_experiments'
sys.path.insert(0, str(OLD))

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
import region_geometry as geometry
import ring_area

BASE_PROJECTION = geometry.AreaProjection
PRIMARY_TOLERANCE = 1e-4
STRICT_TOLERANCE = 1e-5


class RingAreaProjection(BASE_PROJECTION):
    """Preserve native area factors, replacing only area-QA densification."""

    def area(self, polygon, segment_m=2500.):
        return ring_area.geodesic_area(polygon, self.inverse, self.geod,
                                       segment_m)


def wrapper_metadata(tolerance):
    return dict(base_sha256=geometry.file_hash(Path(geometry.__file__)),
        wrapper_sha256=geometry.file_hash(Path(__file__)),
        area_helper_sha256=geometry.file_hash(Path(ring_area.__file__)),
        jacobian_residual_tolerance=tolerance, scalar_only=True,
        simplification_symmetric_difference_tolerance=1e-4,
        operation='Frozen clipping/P1 algorithms in a new folder; native '
                  'ring-wise area QA; scalar-only affine-J tolerance.')


def check_base():
    previous = json.loads((OLD / 'cache/France/geometry_report.json').
                          read_text())
    actual = geometry.file_hash(Path(geometry.__file__))
    if actual != previous['source_hashes']['generator']:
        raise ValueError('Frozen geometry generator changed')


def area_equivalence():
    polygon = Polygon([(600000, 6300000), (800000, 6300000),
        (800000, 6500000), (600000, 6500000)], holes=[
        [(640000, 6340000), (680000, 6340000),
         (680000, 6380000), (640000, 6380000)]])
    island = Polygon([(850000, 6400000), (850100, 6400000),
                      (850000, 6400100)])
    cases = [polygon, shapely.reverse(polygon),
             MultiPolygon([polygon, island])]
    before, after = BASE_PROJECTION(2154), RingAreaProjection(2154)
    rows = []
    for index, item in enumerate(cases):
        original_wkb = item.wkb
        for spacing in [2500., 5000.]:
            original = before.area(item, spacing)
            revised = after.area(item, spacing)
            relative = abs(revised - original) / original
            if relative > 1e-10 or item.wkb != original_wkb:
                raise ValueError('Ring-wise area QA changed area/coordinates')
            rows.append(dict(case=index, spacing_m=spacing,
                original_km2=original, ringwise_km2=revised,
                relative_difference=relative))
    return dict(passed=True, comparisons=rows,
        maximum_relative_difference=max(row['relative_difference']
                                        for row in rows))


def prepare_france():
    check_base()
    boundary = HERE / 'boundaries/France_regions.geojson'
    manifest = HERE / 'boundaries/France_boundary_manifest.json'
    if not boundary.exists() or not manifest.exists():
        raise ValueError('Final France boundary files are not ready')
    boundary_report = json.loads(manifest.read_text())
    expected = boundary_report.get('boundary_files', {}).get(
        'France_regions.geojson', {}).get('sha256')
    if (not boundary_report.get('frozen_utc')
            or geometry.file_hash(boundary) != expected):
        raise ValueError('France source does not match its frozen manifest')
    metadata = wrapper_metadata(PRIMARY_TOLERANCE)
    output = HERE / 'cache/France'
    report_path = output / 'geometry_report.json'
    if report_path.exists():
        existing = json.loads(report_path.read_text())
        if existing.get('scalar_only_geometry_wrapper') != metadata:
            raise ValueError('Existing geometry uses a different wrapper')

    audit = area_equivalence()
    geometry.HERE = HERE
    geometry.AreaProjection = RingAreaProjection
    geometry.JACOBIAN_TOLERANCE = PRIMARY_TOLERANCE
    report = geometry.prepare_country('France')
    report['scalar_only_geometry_wrapper'] = metadata
    report['boundary_manifest_sha256'] = geometry.file_hash(manifest)
    report['area_qa_equivalence'] = audit
    report['strict_sensitivity_status'] = 'pending'
    geometry.write_json(report_path, report)
    return report


def tighten_geometry():
    """Refine only primary cells failing the stricter Jacobian criterion."""
    check_base()
    source = HERE / 'cache/France'
    destination = HERE / 'validation_geometry_strict/France'
    destination.mkdir(parents=True, exist_ok=True)
    primary_path = source / 'integration_geometry.npz'
    primary_report = json.loads((source / 'geometry_report.json').read_text())
    if not primary_report.get('passed'):
        raise ValueError('Primary geometry is not complete')
    with np.load(primary_path, allow_pickle=False) as saved:
        primary = {key: saved[key] for key in saved.files}
    with np.load(geometry.ROOT / 'mesh/France/mesh.npz') as saved:
        mesh_vertices = saved['vertices']
        mesh_indices = saved['triangles']
    regions = json.loads((source / 'regions.json').read_text())
    bad = primary['jacobian_relative_residual'] > STRICT_TOLERANCE
    arrays = {key: value[~bad].copy() for key, value in primary.items()}
    projection = RingAreaProjection(2154)
    history = []

    if np.any(bad):
        source_cells = np.flatnonzero(bad)
        parent_ids = primary['parent_triangle_index'][bad]
        mesh_coordinates = mesh_vertices[mesh_indices[parent_ids]]
        vertices = np.einsum('nvi,nid->nvd',
            primary['barycentric'][bad], mesh_coordinates)
        geometry.JACOBIAN_TOLERANCE = STRICT_TOLERANCE
        result = geometry.refine_jacobian(vertices, parent_ids, source_cells,
                                           projection)
        vertices, parents, cells, levels, residual, history = result
        parents_coordinates = mesh_vertices[mesh_indices[parents]]
        origins = parents_coordinates[:, 0]
        matrix = np.stack((parents_coordinates[:, 1] - origins,
                           parents_coordinates[:, 2] - origins), axis=-1)
        uv = np.einsum('nij,nvj->nvi', np.linalg.inv(matrix),
                       vertices - origins[:, None])
        barycentric = np.concatenate(
            (1 - uv.sum(axis=2, keepdims=True), uv), axis=2)
        if barycentric.min() < -1e-8 or barycentric.max() > 1 + 1e-8:
            raise ValueError('Strict child lies outside original P1 triangle')
        children = dict(vertex_ids=mesh_indices[parents],
            barycentric=barycentric, jacobian=projection.jacobian(vertices),
            region_index=primary['region_index'][cells],
            parent_triangle_index=parents,
            native_area_km2=geometry.native_area(vertices),
            jacobian_refinement_level=(
                primary['jacobian_refinement_level'][cells] + levels),
            jacobian_relative_residual=residual)
        for key, values in children.items():
            arrays[key] = np.concatenate((arrays[key], values))

    order = np.lexsort((arrays['parent_triangle_index'],
                        arrays['region_index']))
    arrays = {key: value[order] for key, value in arrays.items()
              if key != 'native_weight'}
    indices = arrays['region_index']
    cells_area = arrays['native_area_km2'] * arrays['jacobian'].mean(axis=1)
    area = np.bincount(indices, weights=cells_area, minlength=len(regions))
    arrays['native_weight'] = arrays['native_area_km2'] / area[indices]
    normalized = np.bincount(indices, weights=arrays['native_weight']
        * arrays['jacobian'].mean(axis=1), minlength=len(regions))
    np.testing.assert_allclose(normalized, 1, atol=5e-13)

    for index, region in enumerate(regions):
        selected = indices == index
        previous_native = region['native_area_km2']
        native = float(arrays['native_area_km2'][selected].sum())
        np.testing.assert_allclose(native, previous_native, rtol=1e-9)
        region.update(cells=int(selected.sum()),
            native_area_km2=native, physical_area_km2=float(area[index]),
            maximum_jacobian_relative_residual=float(
                arrays['jacobian_relative_residual'][selected].max()),
            maximum_jacobian_refinement_level=int(
                arrays['jacobian_refinement_level'][selected].max()),
            affine_area_geodesic_relative_error=float(abs(
                area[index] / region['covered_geodesic_area_km2'] - 1)))
    path = destination / 'integration_geometry.npz'
    with path.with_suffix('.npz.tmp').open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix('.npz.tmp').replace(path)
    geometry.write_json(destination / 'regions.json', regions)
    report = dict(primary_report, regions=regions,
        prepared_utc=datetime.now(timezone.utc).isoformat(),
        scalar_only_geometry_wrapper=wrapper_metadata(STRICT_TOLERANCE),
        primary_geometry_sha256=geometry.file_hash(primary_path),
        arrays_sha256=geometry.file_hash(path),
        integration_cells=len(indices),
        jacobian_residual_tolerance=STRICT_TOLERANCE,
        maximum_jacobian_relative_residual=float(
            arrays['jacobian_relative_residual'].max()),
        strict_refinement=dict(primary_cells=int(len(bad)),
            refined_primary_cells=int(bad.sum()), history=history,
            coastline_or_triangulation_repeated=False))
    if report['maximum_jacobian_relative_residual'] > STRICT_TOLERANCE:
        raise ValueError('Strict refinement did not meet Jacobian criterion')
    geometry.write_json(destination / 'geometry_report.json', report)
    print('France strict geometry ready:', len(indices), 'cells;', int(
        bad.sum()), 'primary cells refined', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    result = tighten_geometry() if args.strict else prepare_france()
    print(json.dumps(dict(passed=result['passed'],
        cells=result['integration_cells'],
        maximum_jacobian_relative_residual=result[
            'maximum_jacobian_relative_residual'])), flush=True)
