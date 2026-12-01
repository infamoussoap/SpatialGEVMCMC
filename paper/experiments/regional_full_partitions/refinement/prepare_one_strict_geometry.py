"""Tighten one refined-region cache using the unchanged scalar refiner."""
import os
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '1'

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import refine_scalar_geometry as refiner
from scalar_moments import file_hash, write_json


def tighten_region(region):
    source = HERE / 'geometry_work/Canada' / region / 'cache/Canada'
    original = source / 'integration_geometry.npz'
    before = file_hash(original)
    base_report = json.loads((source / 'geometry_report.json').read_text())
    if (not base_report.get('passed')
            or base_report['region_order'] != [region]
            or before != base_report['arrays_sha256']):
        raise ValueError('Coarse region cache has not passed')

    workspace = HERE / 'strict_by_region' / region
    cache = workspace / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    link = cache / 'Canada'
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != source:
            raise ValueError('Strict workspace points to another source')
    else:
        link.symlink_to(source, target_is_directory=True)

    refiner.HERE = workspace
    report = refiner.tighten('Canada')
    output = workspace / 'validation_geometry_strict/Canada'
    with np.load(output / 'integration_geometry.npz') as saved:
        indices = saved['region_index']
        levels = saved['jacobian_refinement_level']
    for index, region_record in enumerate(report['regions']):
        region_record['maximum_jacobian_refinement_level'] = int(
            levels[indices == index].max())
        region_record['affine_area_geodesic_relative_error'] = abs(
            region_record['physical_area_km2']
            / region_record['covered_geodesic_area_km2'] - 1)
    report.update(strict_region_wrapper=dict(region_id=region,
        wrapper_sha256=file_hash(Path(__file__)),
        coarse_geometry_path=str(original), coarse_geometry_sha256=before,
        coarse_report_sha256=file_hash(source / 'geometry_report.json'),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        coastline_or_triangulation_repeated=False))
    if file_hash(original) != before:
        raise ValueError('Coarse geometry changed during strict preparation')
    write_json(output / 'geometry_report.json', report)
    write_json(output / 'regions.json', report['regions'])
    print(region, 'strict cache ready:', output, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region', required=True, choices=[
        'british_columbia', 'canadas_north', 'ontario', 'quebec'])
    args = parser.parse_args()
    tighten_region(args.region)
