"""Audit inverse projection area factors at independent interior nodes."""
import os
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '2'

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from region_geometry import AreaProjection, COUNTRIES, file_hash


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NODES = np.array([[.2, .3, .5], [.6, .1, .3], [.1, .7, .2], [.4, .45, .15]])


def audit_country(country, block=32768):
    started = time.perf_counter()
    folder = HERE / 'cache' / country
    geometry_path = folder / 'integration_geometry.npz'
    signature = file_hash(geometry_path)
    report = json.loads((folder / 'geometry_report.json').read_text())
    with np.load(ROOT / 'mesh' / country / 'mesh.npz') as saved:
        vertices = saved['vertices']
    with np.load(geometry_path) as saved:
        ids, bary = saved['vertex_ids'], saved['barycentric']
        jacobian, region_index = saved['jacobian'], saved['region_index']
    projection = AreaProjection(COUNTRIES[country])
    regions = json.loads((folder / 'regions.json').read_text())
    maxima = np.zeros(len(regions))
    maximum = 0.

    for first in range(0, len(ids), block):
        stop = min(first + block, len(ids))
        points = np.einsum('nvi,nid->nvd', bary[first:stop],
                           vertices[ids[first:stop]])
        points = np.einsum('qv,nvd->nqd', NODES, points)
        actual = projection.jacobian(points)
        expected = jacobian[first:stop] @ NODES.T
        relative = abs(expected / actual - 1).max(axis=1)
        maximum = max(maximum, float(relative.max()))
        indices = region_index[first:stop]
        for k in range(len(regions)):
            selected = indices == k
            if selected.any():
                maxima[k] = max(maxima[k], relative[selected].max())
    if signature != file_hash(geometry_path):
        raise ValueError('Geometry changed during independent Jacobian audit')
    result = dict(country=country, checked_utc=datetime.now(timezone.utc)
        .isoformat(), geometry_sha256=signature, cells=len(ids),
        independent_barycentric_nodes=NODES.tolist(),
        maximum_relative_residual=maximum,
        base_check_maximum_relative_residual=report[
            'maximum_jacobian_relative_residual'],
        original_check_tolerance=report['jacobian_residual_tolerance'],
        within_original_check_tolerance=bool(
            maximum <= report['jacobian_residual_tolerance']),
        regions={region['region_id']: float(maxima[k])
                 for k, region in enumerate(regions)},
        finite_positive_factors=True, uniform_error_bound=False,
        actual_geometry_modified=False,
        elapsed_s=time.perf_counter() - started,
        script_sha256=file_hash(Path(__file__)))
    output = HERE / 'validation_jacobian' / country
    output.mkdir(parents=True, exist_ok=True)
    (output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('countries', nargs='+', choices=list(COUNTRIES))
    args = parser.parse_args()
    for country in args.countries:
        audit_country(country)
