"""Check compressed scalar integrals against every saved original B draw."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numba as nb
import numpy as np

from scalar_moments import (HERE, REGIONAL, DrawAdapter, file_hash,
                            integrate_saved, prepare_cache, read_json,
                            write_json)
from draw_adapter import coefficient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('country', choices=['France', 'Canada'])
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=10)
    args = parser.parse_args()
    nb.set_num_threads(args.threads)
    folder = HERE / 'cache' / args.country
    path = folder / 'validation_moments.npz'
    if not path.with_suffix('.json').exists():
        geometry = REGIONAL / 'cache' / args.country
        prepare_cache(args.country, geometry / 'integration_geometry.npz',
                      path)

    cache = dict(np.load(path))
    metadata = read_json(path.with_suffix('.json'))
    adapter = DrawAdapter(args.country)
    references = {method: np.load(REGIONAL / 'outputs' / args.country
        / method / 'area_average.npy', mmap_mode='r')
        for method in ['MCMC', 'MQ', 'TAYLOR_THIRD', 'VBC']}
    errors = {method: dict(draws=0, maximum_absolute_error=0.,
        maximum_relative_error=0., maximum_analytic_error_bound=0.,
        elapsed_s=0.) for method in references}

    def check(method, first, stop, mu, eta, xi):
        started = time.perf_counter()
        values, bound = integrate_saved(mu, eta, coefficient(xi), cache)
        expected = references[method][first:stop]
        difference = np.abs(values - expected)
        tolerance = bound + 1e-9 + 1e-11 * np.abs(expected)
        assert np.isfinite(values).all() and (difference <= tolerance).all()
        record = errors[method]
        record['draws'] += stop - first
        record['maximum_absolute_error'] = max(
            record['maximum_absolute_error'], float(difference.max()))
        record['maximum_relative_error'] = max(
            record['maximum_relative_error'],
            float((difference / np.maximum(1., np.abs(expected))).max()))
        record['maximum_analytic_error_bound'] = max(
            record['maximum_analytic_error_bound'], float(bound.max()))
        record['elapsed_s'] += time.perf_counter() - started

    for first, stop, mu, eta, xi in adapter.iter_mcmc(args.batch_size):
        check('MCMC', first, stop, mu, eta, xi)
    for batch in adapter.iter_approximations(args.batch_size):
        first, stop, fields, xi = batch
        for method, (mu, eta) in fields.items():
            check(method, first, stop, mu, eta, xi)
    assert errors['MCMC']['draws'] == adapter.mcmc_draws
    assert all(errors[method]['draws'] == 20000 for method in list(errors)[1:])
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        passed=True, country=args.country, methods=errors,
        all_saved_original_region_draws_checked=True,
        relative_Poisson_tolerance=metadata['relative_Taylor_tail_tolerance'],
        validation_tolerance='Analytic truncation/basis bound plus1e-9 '
            'absolute and1e-11 relative floating summation comparison budget',
        cache_sha256=file_hash(path), source_sha256=file_hash(
            HERE / 'scalar_moments.py'),
        reference_outputs_modified=False, new_sampling=False,
        threads=args.threads, first_call_includes_JIT=True)
    write_json(folder / 'validation_against_saved_B.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
