"""Evaluate area averages and exceedance curves on saved posterior draws."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

HERE = Path(__file__).resolve().parent
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '2')
os.environ.setdefault('NUMBA_CACHE_DIR', str(HERE / 'cache/numba'))

import numba
import numpy as np

from draw_adapter import DrawAdapter, coefficient
from integrals import integrate_draws

COUNTRIES = ['UK', 'France', 'Canada']
METHODS = ['MCMC', 'MQ', 'TAYLOR_THIRD', 'VBC']


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def threshold_grid(country):
    if country == 'UK':
        return np.linspace(0, 400, 201)
    if country == 'France':
        return np.linspace(25, 55, 201)
    return np.linspace(0, 1000, 201)


def load_geometry(country):
    folder = HERE / 'cache' / country
    path = folder / 'integration_geometry.npz'
    with np.load(path, allow_pickle=False) as saved:
        geometry = {key: saved[key].copy() for key in saved.files}
    regions = read_json(folder / 'regions.json')
    index = geometry['region_index']
    counts = np.bincount(index, minlength=len(regions))
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    assert np.array_equal(index, np.repeat(np.arange(len(regions)), counts))
    assert (geometry['jacobian'] > 0).all()
    mass = geometry['native_weight'] * geometry['jacobian'].mean(axis=1)
    for region in range(len(regions)):
        sl = slice(offsets[region], offsets[region + 1])
        np.testing.assert_allclose(mass[sl].sum(), 1, atol=1e-11)
        assert regions[region]['covered_fraction'] >= 1 - 1e-7
    geometry['offsets'] = offsets
    return geometry, regions, path


def allocate_arrays(folder, draws, regions, points):
    folder.mkdir(parents=True, exist_ok=True)
    shapes = dict(area_average=(draws, regions),
        exceedance=(draws, regions, points),
        exceedance_lower=(draws, regions, points),
        exceedance_upper=(draws, regions, points),
        numerical_width=(draws, regions), leaves=(draws, regions),
        refinement_passes=(draws, regions))
    arrays = {}
    for name, shape in shapes.items():
        path = folder / f'{name}.npy'
        dtype = np.int64 if name in ['leaves', 'refinement_passes'] else float
        if path.exists():
            array = np.load(path, mmap_mode='r+')
            assert array.shape == shape, name
        else:
            array = np.lib.format.open_memmap(path, mode='w+', dtype=dtype,
                                             shape=shape)
        arrays[name] = array
    return arrays


def restore_complete_marker(folder, status, counts, regions, points,
                             tolerance):
    for method in METHODS:
        count = counts[method]
        if status['next_draw'][method] != count:
            raise ValueError('Completed status has an incomplete prefix')
        base = folder / method
        average = np.load(base / 'area_average.npy', mmap_mode='r')
        assert average.shape == (count, regions)
        assert np.isfinite(average).all()
        values = {name: np.load(base / f'{name}.npy', mmap_mode='r')
                  for name in ['exceedance', 'exceedance_lower',
                               'exceedance_upper']}
        assert all(value.shape == (count, regions, points)
                   for value in values.values())
        for first in range(0, count, 512):
            sl = slice(first, min(first + 512, count))
            midpoint, lower, upper = (values[name][sl] for name in values)
            assert all(np.isfinite(value).all()
                       for value in [midpoint, lower, upper])
            assert lower.min() >= 0 and upper.max() <= 1
            assert (upper - lower).max() <= tolerance + 1e-10
            assert (lower <= upper + 1e-10).all()
            np.testing.assert_allclose(midpoint, (lower + upper) / 2,
                                       atol=1e-14, rtol=1e-13)
            assert (np.diff(midpoint, axis=-1) <= 1e-10).all()
    write_json(folder / 'complete.json', status)


def evaluate_batch(mu, eta, xi, geometry, grid, tolerance,
                   kernel=integrate_draws):
    result = kernel(mu, eta, coefficient(xi),
        geometry['vertex_ids'], geometry['barycentric'],
        geometry['jacobian'], geometry['native_weight'], geometry['offsets'],
        grid, tolerance=tolerance)
    means, lower, upper, widths, leaves, passes = result
    if not np.isfinite(means).all() or not np.isfinite(lower).all():
        raise FloatingPointError('Nonfinite regional functionals')
    if not np.isfinite(upper).all() or widths.max() > tolerance + 1e-10:
        raise ArithmeticError('Exceedance integration bound exceeds tolerance')
    if (lower > upper + 1e-10).any():
        raise ArithmeticError('Inverted exceedance bounds')
    if (np.diff(lower, axis=-1) > 1e-10).any():
        raise ArithmeticError('Nonmonotone lower exceedance curve')
    if (np.diff(upper, axis=-1) > 1e-10).any():
        raise ArithmeticError('Nonmonotone upper exceedance curve')
    return dict(area_average=means, exceedance=(lower + upper) / 2,
        exceedance_lower=lower, exceedance_upper=upper,
        numerical_width=widths, leaves=leaves, refinement_passes=passes)


def run_country(country, batch_size, tolerance, pilot=0):
    geometry, regions, geometry_path = load_geometry(country)
    adapter = DrawAdapter(country)
    adapter.ensure_gaussian_cache()
    kernel = integrate_draws
    if country == 'Canada':
        from integrals_incremental import integrate_draws as incremental
        kernel = incremental
    source_signature = adapter.cache_report['source_identity']['signature']
    grid = threshold_grid(country)
    folder = HERE / ('pilot' if pilot else 'outputs') / country
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(country=country, methods=METHODS,
        model_fingerprint=adapter.model_fingerprint,
        geometry_sha256=file_hash(geometry_path),
        regions_sha256=file_hash(geometry_path.with_name('regions.json')),
        adapter_source_signature=source_signature,
        gaussian_cache_sha256=adapter.cache_report['cache_sha256'],
        integrator_sha256=file_hash(HERE / 'integrals.py'),
        grid=grid.tolist(), area_fraction_bound_width=tolerance,
        batch_size=batch_size, pilot_draws=pilot,
        mcmc_chains=adapter.chains,
        mcmc_retained_per_chain=adapter.retained_per_chain,
        approximation_draws=adapter.approximation_draws,
        area_measure='Affine ellipsoidal projection Jacobian on clipped land',
        fractions='Midpoints of tangent/chord affine exceedance bounds',
        credible_intervals='Pointwise posterior quantiles of draw-level area')
    if country == 'Canada':
        config.update(integrator_variant='Incremental identical cell bounds',
            integrator_driver_sha256=file_hash(
                HERE / 'integrals_incremental.py'))
    path = folder / 'configuration.json'
    if path.exists() and read_json(path) != config:
        raise ValueError('Saved regional configuration changed: ' + country)
    write_json(path, config)
    write_json(folder / 'regions.json', regions)
    np.save(folder / 'thresholds.npy', grid)
    status_path = folder / 'status.json'
    status = read_json(status_path) if status_path.exists() else dict(
        country=country, next_draw={method: 0 for method in METHODS},
        elapsed_s={method: 0. for method in METHODS}, complete=False)
    counts = {method: adapter.mcmc_draws if method == 'MCMC' else 20000
              for method in METHODS}
    if pilot:
        counts = {method: min(count, pilot)
                  for method, count in counts.items()}
    if status.get('complete'):
        restore_complete_marker(folder, status, counts, len(regions),
                                 len(grid), tolerance)
        print(country + ' already complete; outputs verified', flush=True)
        return
    arrays = {}
    for method in METHODS:
        draws = counts[method]
        arrays[method] = allocate_arrays(folder / method, draws,
                                          len(regions), len(grid))

    def commit(method, first, stop, mu, eta, xi):
        if stop <= status['next_draw'][method]:
            return
        if first != status['next_draw'][method]:
            raise ValueError('Regional output prefix has a gap')
        started = time.perf_counter()
        values = evaluate_batch(mu, eta, xi, geometry, grid, tolerance,
                                 kernel=kernel)
        for name, value in values.items():
            arrays[method][name][first:stop] = value
            arrays[method][name].flush()
        status['next_draw'][method] = stop
        status['elapsed_s'][method] += time.perf_counter() - started
        status['updated_utc'] = datetime.now(timezone.utc).isoformat()
        status['method'] = method
        write_json(status_path, status)
        if first == 0 or stop % (16 * batch_size) == 0:
            total = len(arrays[method]['area_average'])
            width = values['numerical_width'].max()
            print(f'{country} {method}: {stop}/{total} '
                  f'draws; max bound width={width:.3g}; '
                  f'{status["elapsed_s"][method]:.1f}s', flush=True)

    for first, stop, mu, eta, xi in adapter.iter_mcmc(batch_size):
        if pilot and first >= pilot:
            break
        if pilot and stop > pilot:
            length = pilot - first
            mu, eta, xi = mu[:length], eta[:length], xi[:length]
            stop = pilot
        commit('MCMC', first, stop, mu, eta, xi)
    for first, stop, fields, xi in adapter.iter_approximations(batch_size):
        if pilot and first >= pilot:
            break
        if pilot and stop > pilot:
            fields = {method: (mu[:pilot - first], eta[:pilot - first])
                      for method, (mu, eta) in fields.items()}
            xi, stop = xi[:pilot - first], pilot
        for method in METHODS[1:]:
            mu, eta = fields[method]
            commit(method, first, stop, mu, eta, xi)

    for method in METHODS:
        assert status['next_draw'][method] == counts[method]
    status.update(complete=True, completed_utc=datetime.now(timezone.utc)
                  .isoformat(), max_numerical_width={method:
        float(arrays[method]['numerical_width'].max()) for method in METHODS})
    write_json(status_path, status)
    write_json(folder / 'complete.json', status)
    print(country + ' complete: ' + json.dumps(status['elapsed_s']),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--countries', nargs='+', choices=COUNTRIES,
                         default=COUNTRIES)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--tolerance', type=float, default=1e-3)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--pilot', type=int, default=0)
    args = parser.parse_args()
    numba.set_num_threads(args.threads)
    print('Numba parallel threads:', numba.get_num_threads(), flush=True)
    assert 0 < args.tolerance <= .005
    assert shutil.disk_usage(HERE).free > 15e9
    with (HERE / 'run.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for country in args.countries:
            run_country(country, args.batch_size, args.tolerance, args.pilot)


if __name__ == '__main__':
    main()
