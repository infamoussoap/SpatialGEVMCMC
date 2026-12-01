"""Merge strict regional operators using the unchanged canonical merger."""
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import prepare_refined_canada_geometry as merger


HERE = Path(__file__).resolve().parent


def main():
    boundary = HERE / 'boundaries/Canada_regions.geojson'
    order = json.loads((HERE.parent / 'reuse_map.json').read_text())[
        'new_region_order']['Canada']
    output = HERE / 'strict_merged'
    results = []
    source_records = {}
    for index, key in enumerate(order):
        source = (HERE / 'strict_by_region' / key
                  / 'validation_geometry_strict/Canada')
        report = json.loads((source / 'geometry_report.json').read_text())
        path = source / 'integration_geometry.npz'
        if (not report['passed'] or report['arrays_sha256']
                != merger.digest(path)
                or report['maximum_jacobian_relative_residual'] > 1e-5):
            raise ValueError('Strict regional geometry has not passed')
        if report['region_order'] != [key]:
            raise ValueError('Strict regional ordering differs')
        source_records[key] = dict(arrays_sha256=merger.digest(path),
            report_sha256=merger.digest(source / 'geometry_report.json'))

        work = output / 'inputs' / key
        (work / 'cache').mkdir(parents=True, exist_ok=True)
        link = work / 'cache/Canada'
        if link.exists() or link.is_symlink():
            if not link.is_symlink() or link.resolve() != source:
                raise ValueError('Strict merger input points elsewhere')
        else:
            link.symlink_to(source, target_is_directory=True)
        results.append(dict(index=index, region_id=key, work=str(work)))

    merger.HERE = output
    merger.J_TOLERANCE = 1e-5
    merger.merge_workers(results, boundary, perf_counter())
    report_path = output / 'cache/Canada/geometry_report.json'
    report = json.loads(report_path.read_text())
    report.update(strict_piece_merge=dict(
        wrapper_sha256=merger.digest(Path(__file__)),
        source_records=source_records,
        primary_geometry_sha256=merger.digest(
            HERE / 'cache/Canada/integration_geometry.npz'),
        no_CDT_or_Jacobian_refinement_repeated=True,
        completed_utc=datetime.now(timezone.utc).isoformat()))
    merger.write_json(report_path, report)
    print('Strict Canadian merged operator ready:', report_path, flush=True)


if __name__ == '__main__':
    main()
