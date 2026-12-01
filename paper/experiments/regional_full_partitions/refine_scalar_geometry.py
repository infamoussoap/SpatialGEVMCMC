"""Tighten only the cached cells failing a stricter native-J criterion."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys

import numpy as np

from scalar_moments import HERE, REGIONAL, file_hash, read_json, write_json

sys.path.insert(0, str(REGIONAL))
import region_geometry as geometry

EPSG = dict(France=2154, Canada=3347)


def tighten(country):
    source = HERE / 'cache' / country
    output = HERE / 'validation_geometry_strict' / country
    output.mkdir(parents=True, exist_ok=True)
    original = source / 'integration_geometry.npz'
    report = read_json(source / 'geometry_report.json')
    assert report['passed'] and file_hash(original) == report['arrays_sha256']
    with np.load(original) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    bad = arrays['jacobian_relative_residual'] > 1e-5
    destination = output / 'integration_geometry.npz'
    if not bad.any():
        shutil.copy2(original, destination)
        shutil.copy2(source / 'regions.json', output / 'regions.json')
        revised = dict(report, jacobian_residual_tolerance=1e-5,
            primary_geometry_sha256=report['arrays_sha256'],
            arrays_sha256=file_hash(destination),
            strict_generator_sha256=file_hash(Path(__file__)),
            strict_refinement=dict(refined_primary_cells=0,
                all_numeric_arrays_bitwise_identical=True,
                maximum_B_change_all_fields=0., maximum_CDF_K_change=0.))
        write_json(output / 'geometry_report.json', revised)
        print(country, 'already satisfies strict J; arrays copied exactly',
              flush=True)
        return revised

    with np.load(geometry.ROOT / 'mesh' / country / 'mesh.npz') as mesh:
        coordinates, triangles = mesh['vertices'], mesh['triangles']
    projection = geometry.AreaProjection(EPSG[country])
    parents = arrays['parent_triangle_index'][bad]
    source_cells = np.flatnonzero(bad)
    vertices = np.einsum('nvi,nid->nvd', arrays['barycentric'][bad],
                         coordinates[triangles[parents]])
    geometry.JACOBIAN_TOLERANCE = 1e-5
    result = geometry.refine_jacobian(vertices, parents, source_cells,
                                       projection)
    vertices, parents, cells, levels, residual, history = result
    parent_coordinates = coordinates[triangles[parents]]
    origin = parent_coordinates[:, 0]
    matrix = np.stack((parent_coordinates[:, 1] - origin,
                       parent_coordinates[:, 2] - origin), axis=-1)
    uv = np.einsum('nij,nvj->nvi', np.linalg.inv(matrix),
                   vertices - origin[:, None])
    barycentric = np.concatenate((1 - uv.sum(axis=2, keepdims=True), uv),
                                 axis=2)
    assert barycentric.min() >= -1e-8 and barycentric.max() <= 1 + 1e-8
    child = dict(vertex_ids=triangles[parents], barycentric=barycentric,
        jacobian=projection.jacobian(vertices),
        region_index=arrays['region_index'][cells],
        parent_triangle_index=parents,
        native_area_km2=geometry.native_area(vertices),
        jacobian_refinement_level=(arrays['jacobian_refinement_level'][cells]
                                   + levels),
        jacobian_relative_residual=residual)
    output_arrays = {name: np.concatenate((value[~bad], child[name]))
                     for name, value in arrays.items()
                     if name != 'native_weight'}
    order = np.lexsort((output_arrays['parent_triangle_index'],
                        output_arrays['region_index']))
    output_arrays = {name: value[order]
                     for name, value in output_arrays.items()}
    indices = output_arrays['region_index']
    areas = output_arrays['native_area_km2']
    J = output_arrays['jacobian']
    mass = np.bincount(indices, weights=areas * J.mean(axis=1))
    output_arrays['native_weight'] = areas / mass[indices]
    np.testing.assert_allclose(np.bincount(indices,
        weights=output_arrays['native_weight'] * J.mean(axis=1)), 1,
        rtol=0, atol=1e-10)
    regions = read_json(source / 'regions.json')
    for j, region in enumerate(regions):
        mask = indices == j
        original_native = arrays['native_area_km2'][
            arrays['region_index'] == j].sum()
        np.testing.assert_allclose(areas[mask].sum(), original_native,
                                   rtol=1e-9, atol=1e-9)
        region.update(cells=int(mask.sum()),
            native_area_km2=float(areas[mask].sum()),
            physical_area_km2=float(mass[j]),
            maximum_jacobian_relative_residual=float(output_arrays[
                'jacobian_relative_residual'][mask].max()))
    np.savez_compressed(destination, **output_arrays)
    write_json(output / 'regions.json', regions)
    revised = dict(report, regions=regions,
        prepared_utc=datetime.now(timezone.utc).isoformat(),
        primary_geometry_sha256=report['arrays_sha256'],
        arrays_sha256=file_hash(destination),
        integration_cells=len(indices), jacobian_residual_tolerance=1e-5,
        maximum_jacobian_relative_residual=float(output_arrays[
            'jacobian_relative_residual'].max()),
        strict_refinement=dict(refined_primary_cells=int(bad.sum()),
            history=history, coastline_or_CDT_repeated=False),
        strict_generator_sha256=file_hash(Path(__file__)))
    assert revised['maximum_jacobian_relative_residual'] <= 1e-5
    write_json(output / 'geometry_report.json', revised)
    print(country, 'strict J geometry complete;', int(bad.sum()),
          'coarse cells refined', flush=True)
    return revised


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('country', choices=['France', 'Canada'])
    tighten(parser.parse_args().country)
