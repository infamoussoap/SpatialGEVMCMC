"""Check new-region scalar compression against frozen fine-cell integrals."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numba as nb
import numpy as np

from scalar_moments import (HERE, DrawAdapter, file_hash, integrate_saved,
                            read_json, write_json)
from draw_adapter import coefficient
from integrals import interpolate_values, smooth_triangle


@nb.njit(cache=False, parallel=True)
def direct_scalar(mu, eta, factors, ids, bary, J, weights, offsets):
    result = np.zeros((len(mu), len(offsets) - 1))
    for draw in nb.prange(len(mu)):
        for region in range(len(offsets) - 1):
            for cell in range(offsets[region], offsets[region + 1]):
                loc = interpolate_values(mu[draw], ids[cell], bary[cell])
                logs = interpolate_values(eta[draw], ids[cell], bary[cell])
                result[draw, region] += smooth_triangle(loc, logs, J[cell],
                    factors[draw], weights[cell])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('country', choices=['France', 'Canada'])
    parser.add_argument('--geometry-folder', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    nb.set_num_threads(args.threads)
    folder = args.geometry_folder or HERE / 'cache' / args.country
    source = folder / 'integration_geometry.npz'
    with np.load(source) as saved:
        geometry = {name: saved[name] for name in saved.files}
    cache = dict(np.load(folder / 'scalar_moments.npz'))
    counts = np.bincount(geometry['region_index'])
    offsets = np.r_[0, np.cumsum(counts)]
    adapter = DrawAdapter(args.country)
    n = adapter.retained_per_chain
    selected = np.ravel([[chain * n, (chain + 1) * n - 1]
                         for chain in range(adapter.chains)])
    indices = np.array([0, 19999])
    samples = [('MCMC',
        adapter.mesh_mu.reshape(-1, adapter.n_vertices)[selected],
        adapter.mesh_eta.reshape(-1, adapter.n_vertices)[selected],
        adapter.xi.reshape(-1)[selected])]
    mu = np.load(adapter.cache / 'mu.npy', mmap_mode='r')[indices]
    eta = np.load(adapter.cache / 'eta.npy', mmap_mode='r')[indices]
    xi = np.load(adapter.gaussian / 'xi.npy', mmap_mode='r')[indices]
    for method in ['MQ', 'TAYLOR_THIRD', 'VBC']:
        shift = adapter.field_shifts[method]
        samples.append((method, mu + shift[:adapter.n_vertices],
                        eta + shift[adapter.n_vertices:], xi))
    records = []
    for method, mu, eta, xi in samples:
        factors = coefficient(xi)
        expected = direct_scalar(mu, eta, factors, geometry['vertex_ids'],
            geometry['barycentric'], geometry['jacobian'],
            geometry['native_weight'], offsets)
        actual, bound = integrate_saved(mu, eta, factors, cache)
        difference = np.abs(actual - expected)
        assert (difference <= bound + 1e-9 + 1e-11 * np.abs(expected)).all()
        records.append(dict(method=method, checked_states=len(mu),
            maximum_absolute_error=float(difference.max()),
            maximum_relative_error=float((difference
                / np.maximum(1., np.abs(expected))).max()),
            maximum_analytic_truncation_basis_bound=float(bound.max())))
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        passed=True, country=args.country, methods=records,
        geometry_sha256=file_hash(source),
        moments_sha256=file_hash(folder / 'scalar_moments.npz'),
        MCMC_probes='First and last retained state of every chain',
        Gaussian_probes=indices.tolist(),
        no_new_sampling=True, no_exceedance_curves=True,
        source_sha256=file_hash(Path(__file__)))
    write_json(folder / 'new_geometry_scalar_validation.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
