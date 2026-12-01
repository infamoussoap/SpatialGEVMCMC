"""Merge completed new Canadian geometry without repeating any worker."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import shapely
from shapely.geometry import shape

import prepare_refined_canada_geometry as geometry
import triangulation_repair as repair


HERE = Path(__file__).resolve().parent


def normalized_hash(feature):
    polygon = shapely.normalize(shape(feature['geometry']))
    return hashlib.sha256(shapely.to_wkb(polygon)).hexdigest()


def main():
    started = perf_counter()
    boundary = HERE / 'boundaries/Canada_regions.geojson'
    payload = json.loads(boundary.read_text())
    order = json.loads((HERE.parent / 'reuse_map.json').read_text())[
        'new_region_order']['Canada']
    if [f['properties']['region_id'] for f in payload['features']] != order:
        raise ValueError('Final Canadian boundary order differs')
    results, repairs = [], {}
    for index, feature in enumerate(payload['features']):
        key = order[index]
        work = HERE / 'geometry_work/Canada' / key
        path = work / 'cache/Canada/geometry_report.json'
        report = json.loads(path.read_text())
        source = work / 'boundaries/Canada_regions.geojson'
        actual = json.loads(source.read_text())['features']
        if (len(actual) != 1
                or actual[0]['properties'] != feature['properties']):
            raise ValueError('Worker metadata differs from final source')
        if normalized_hash(actual[0]) != normalized_hash(feature):
            raise ValueError('Worker mapped-land geometry differs')
        if not report['passed'] or report['region_order'] != [key]:
            raise ValueError('A Canadian primary worker has not passed')
        if report['source_hashes']['boundary'] != geometry.digest(source):
            raise ValueError('A worker source boundary fingerprint differs')
        if report['arrays_sha256'] != geometry.digest(
                work / 'cache/Canada/integration_geometry.npz'):
            raise ValueError('A worker integration cache changed')
        cfg = report['scalar_geometry_configuration']
        if cfg['jacobian_tolerance'] != 1e-4:
            raise ValueError('Unexpected primary Jacobian criterion')
        if cfg['base_sha256'] != geometry.digest(
                geometry.OLD / 'region_geometry.py'):
            raise ValueError('Frozen old geometry source changed')
        metadata = report.get('triangulation_repair')
        if metadata is not None:
            if metadata['module_sha256'] != geometry.digest(
                    Path(repair.__file__)):
                raise ValueError('Recorded CDT repair module changed')
            repairs[key] = dict(module_sha256=metadata['module_sha256'],
                repaired_clipped_pieces=len(metadata['records']),
                entry_point_sha256=metadata['entry_point_sha256'],
                audit_sha256=geometry.digest(
                    work / 'cache/Canada/triangulation_repair_audit.json'))
        else:
            repairs[key] = dict(applied=False,
                note='This passed worker predates the CDT repair; '
                     'its original source, arrays and report are unchanged.')
        results.append(dict(index=index, region_id=key, work=str(work)))

    del payload, actual, feature
    geometry.merge_workers(results, boundary, started)
    path = HERE / 'cache/Canada/geometry_report.json'
    report = json.loads(path.read_text())
    report.update(triangulation_repair_module_sha256=geometry.digest(
        Path(repair.__file__)), per_region_triangulation_repairs=repairs,
        canonical_merge_entry_point_sha256=geometry.digest(Path(__file__)),
        completed_worker_source_checks_passed=True,
        no_completed_geometry_worker_reexecuted=True)
    geometry.write_json(path, report)
    print('Canonical corrected geometry source checks passed', flush=True)


if __name__ == '__main__':
    main()
