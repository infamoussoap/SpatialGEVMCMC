"""Build new scalar-only Canadian geometry in isolated per-region workers."""
import os
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'experiments/regional_area_experiments'
J_TOLERANCE = 1e-4


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def worker(task):
    index, feature, crs = task
    key = feature['properties']['region_id']
    work = HERE / 'geometry_work/Canada' / key
    source = work / 'boundaries/Canada_regions.geojson'
    write_json(source, dict(type='FeatureCollection', crs=crs,
                           features=[feature]))
    sys.path.insert(0, str(OLD))
    import region_geometry as geometry
    import canada_coverage
    import ring_area

    class RingProjection(geometry.AreaProjection):
        def area(self, geometry_m, segment_m=2500.):
            return ring_area.geodesic_area(geometry_m, self.inverse,
                                           self.geod, segment_m)

    config = dict(boundary_sha256=digest(source),
        mesh_sha256=digest(ROOT / 'mesh/Canada/mesh.npz'),
        base_sha256=digest(Path(geometry.__file__)),
        ring_area_sha256=digest(Path(ring_area.__file__)),
        simplification_sha256=digest(Path(canada_coverage.__file__)),
        wrapper_sha256=digest(Path(__file__)),
        jacobian_tolerance=J_TOLERANCE,
        simplification_symmetric_difference_tolerance=1e-4)
    report_path = work / 'cache/Canada/geometry_report.json'
    array_path = work / 'cache/Canada/integration_geometry.npz'
    if report_path.exists() and array_path.exists():
        previous = json.loads(report_path.read_text())
        if (previous.get('passed')
                and previous.get('scalar_geometry_configuration') == config
                and previous['arrays_sha256'] == digest(array_path)):
            print('Reusing verified region geometry', key, flush=True)
            return dict(index=index, region_id=key, work=str(work))
        raise ValueError('Existing per-region geometry has different inputs')

    geometry.HERE, geometry.ROOT = work, ROOT
    geometry.JACOBIAN_TOLERANCE = J_TOLERANCE
    geometry.AreaProjection = RingProjection
    geometry.simplify_region = canada_coverage.simplify_region
    report = geometry.prepare_country('Canada')
    report['scalar_geometry_configuration'] = config
    write_json(report_path, report)
    print('Region geometry complete', key, report['integration_cells'],
          flush=True)
    return dict(index=index, region_id=key, work=str(work))


def merge_workers(results, boundary, started):
    results = sorted(results, key=lambda item: item['index'])
    blocks, regions, reports = [], [], []
    for index, result in enumerate(results):
        work = Path(result['work']) / 'cache/Canada'
        report = json.loads((work / 'geometry_report.json').read_text())
        if not report['passed'] or report['region_order'] != [
                result['region_id']]:
            raise ValueError('A region worker has not passed')
        if digest(work / 'integration_geometry.npz') != (
                report['arrays_sha256']):
            raise ValueError('A region geometry array fingerprint differs')
        with np.load(work / 'integration_geometry.npz') as saved:
            block = {name: saved[name] for name in saved.files}
        if not np.all(block['region_index'] == 0):
            raise ValueError('Unexpected per-region source indices')
        block['region_index'] = np.full_like(block['region_index'], index)
        blocks.append(block)
        record = json.loads((work / 'regions.json').read_text())[0]
        record['index'] = index
        regions.append(record)
        reports.append(report)
    names = list(blocks[0])
    if any(set(block) != set(names) for block in blocks):
        raise ValueError('Per-region geometry array contracts differ')
    arrays = {name: np.concatenate([block[name] for block in blocks])
              for name in names}
    del blocks
    order = np.lexsort((arrays['parent_triangle_index'],
                        arrays['region_index']))
    arrays = {name: value[order] for name, value in arrays.items()}
    np.testing.assert_allclose(arrays['barycentric'].sum(axis=2), 1.,
                               atol=2e-15)
    physical = arrays['native_weight'] * arrays['jacobian'].mean(axis=1)
    normalization = np.bincount(arrays['region_index'], weights=physical,
                                minlength=len(regions))
    np.testing.assert_allclose(normalization, 1., atol=5e-13)
    if (not np.isfinite(arrays['jacobian']).all()
            or np.any(arrays['jacobian'] <= 0.)
            or np.any(arrays['native_weight'] <= 0.)
            or arrays['jacobian_relative_residual'].max() > J_TOLERANCE):
        raise ValueError('Invalid merged physical-area geometry')
    with np.load(ROOT / 'mesh/Canada/mesh.npz') as mesh:
        expected = mesh['triangles'][arrays['parent_triangle_index']]
        if not np.array_equal(arrays['vertex_ids'], expected):
            raise ValueError('Merged parent-triangle IDs differ')
    output = HERE / 'cache/Canada'
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'integration_geometry.npz'
    temporary = target.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(target)
    write_json(output / 'regions.json', regions)
    report = dict(country='Canada', passed=True,
        prepared_utc=datetime.now(timezone.utc).isoformat(),
        source_hashes=dict(boundary=digest(boundary),
            mesh=digest(ROOT / 'mesh/Canada/mesh.npz'),
            generator=digest(OLD / 'region_geometry.py')),
        crs='EPSG:3347', coordinates='km, in the fixed fitted mesh projection',
        area_measure='Native ellipsoid with positive affine inverse area '
                     'scale',
        ellipsoid=reports[0]['ellipsoid'],
        region_order=[record['region_id'] for record in regions],
        integration_cells=len(arrays['region_index']),
        mesh_vertices=reports[0]['mesh_vertices'],
        mesh_triangles=reports[0]['mesh_triangles'],
        barycentric_coordinate_reconstruction_maximum_km=max(r[
            'barycentric_coordinate_reconstruction_maximum_km']
            for r in reports),
        barycentric_minimum=float(arrays['barycentric'].min()),
        maximum_jacobian_relative_residual=float(arrays[
            'jacobian_relative_residual'].max()),
        jacobian_residual_tolerance=J_TOLERANCE,
        jacobian_residual_check=reports[0]['jacobian_residual_check'],
        simplification_symmetric_difference_tolerance=1e-4,
        drops_positive_polygon_components=False, regions=regions,
        arrays_sha256=digest(target), elapsed_s=perf_counter() - started,
        scalar_only=True, no_exceedance_curve_geometry_rebuilt=True,
        merge=dict(per_region_workers=len(results),
            canonical_sort='region_index,parent_triangle_index',
            normalized_physical_mass=normalization.tolist(),
            region_work=[result['work'] for result in results]),
        scalar_geometry_configuration=dict(wrapper_sha256=digest(
            Path(__file__)), jacobian_tolerance=J_TOLERANCE),
        region_worker_report_sha256={result['region_id']: digest(
            Path(result['work']) / 'cache/Canada/geometry_report.json')
            for result in results})
    write_json(output / 'geometry_report.json', report)
    print('Merged Canadian new-region geometry ready',
          report['integration_cells'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    started = perf_counter()
    boundary = HERE / 'boundaries/Canada_regions.geojson'
    data = json.loads(boundary.read_text())
    expected = json.loads((HERE.parent / 'reuse_map.json').read_text())[
        'new_region_order']['Canada']
    if [f['properties']['region_id'] for f in data['features']] != expected:
        raise ValueError('Canadian new-region order differs from reuse map')
    archive = HERE / 'provenance/canada_region_geometry_source.py'
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copyfile(OLD / 'region_geometry.py', archive)
    if digest(archive) != digest(OLD / 'region_geometry.py'):
        raise ValueError('Frozen base geometry source changed')
    tasks = [(index, feature, data['crs'])
             for index, feature in enumerate(data['features'])]
    n_workers = min(args.workers, len(tasks))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(worker, tasks))
    merge_workers(results, boundary, started)


if __name__ == '__main__':
    main()
