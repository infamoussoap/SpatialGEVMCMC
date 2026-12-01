"""Read current mesh posterior draws without fitting or advancing samplers.

MCMC retains its complete chain-major order. Gaussian draws are replayed
using the recorded seed and RNG batch size, then cached only under tmp.
TMC and VBC use paired deterministic translations of that same base draw.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '2')
os.environ.setdefault('JAX_ENABLE_X64', 'true')
os.environ.setdefault('NUMBA_CACHE_DIR', str(HERE / 'cache/numba'))

import numpy as np

from package._shared.targets import load_saved_fit
from package.mcmc import TriMesh

COUNTRIES = ['UK', 'France', 'Canada']
METHODS = ['MQ', 'TAYLOR_THIRD', 'VBC']


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def coefficient(xi):
    xi = np.asarray(xi, dtype=float)
    g = -np.log(-np.log1p(-.01))
    return np.divide(np.expm1(g * xi), xi, out=np.full_like(xi, g),
                     where=xi != 0)


def checked_error(actual, expected, name, atol=2e-9, rtol=2e-12):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise ValueError('Mismatched shapes: ' + name)
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Nonfinite comparison: ' + name)
    error = float(np.max(abs(actual - expected))) if actual.size else 0.
    if not np.allclose(actual, expected, rtol=rtol, atol=atol):
        raise ValueError(f'Saved/replayed draws disagree: {name}: {error}')
    return error


class DrawAdapter:
    """Bounded-memory access to all completed current-target mesh draws.

    Parameters
    ----------
    country : str
        UK, France, or Canada.
    cache_dir : pathlib.Path, optional
        Base directory under this experiment's tmp folder. Only Gaussian
        mesh location/log-scale draws are cached; MCMC is read in place.
    """

    def __init__(self, country, cache_dir=None):
        if country not in COUNTRIES:
            raise ValueError('Unknown country: ' + str(country))
        self.country = country
        self.case = ROOT / 'results' / country
        self.gaussian = self.case / 'l_mq/shared_mq'
        self.posterior = self.case / 'mcmc/posterior'
        base = Path(cache_dir) if cache_dir is not None else HERE / 'cache'
        self.cache = base.resolve() / country / 'gaussian_mesh'
        if not self.cache.is_relative_to(HERE):
            raise ValueError('Gaussian caches must remain under '
                             'tmp experiment')

        self.identity = read_json(self.case / 'workflow/target_identity.json')
        self.model_fingerprint = self.identity['model_fingerprint']
        self.n_vertices = self.identity['mesh_vertices']
        self.n_stations = self.identity['stations']
        self.offsets = np.asarray(self.identity['offsets'], dtype=float)
        self.summary = read_json(self.case / 'mcmc/summary.json')
        self.metadata = read_json(self.posterior / 'metadata.json')
        self.chains = self.summary['chains']
        self.retained_per_chain = self.summary['samples_per_chain']
        self.mcmc_draws = self.chains * self.retained_per_chain
        self.gaussian_config = read_json(self.gaussian / 'configuration.json')
        self.approximation_draws = self.gaussian_config['draws']
        self.gaussian_seed = self.gaussian_config['seed']
        self.gaussian_rng_batch = self.gaussian_config['batch_size']
        self.fit = None
        self.source_identity = None
        self.cache_report = None
        self.shift_errors = None

        geometry = ROOT / 'mesh' / country
        self.mesh = TriMesh.load(geometry / 'mesh.npz')
        with np.load(geometry / 'data.npz', allow_pickle=False) as saved:
            station_xy = saved['station_xy'].copy()
        self.B = self.mesh.interpolation(station_xy).matrix()

        self.mesh_mu = np.load(self.posterior / 'mesh_mu.npy', mmap_mode='r')
        self.mesh_eta = np.load(self.posterior / 'mesh_logsigma.npy',
                                mmap_mode='r')
        self.xi = np.load(self.posterior / 'xi_samples.npy', mmap_mode='r')
        self.field_shifts = {'MQ': np.zeros(2 * self.n_vertices)}
        self.station_shifts = {'MQ': np.zeros((self.n_stations, 2))}
        shift_paths = dict(TAYLOR_THIRD=self.case
            / 'l_mq_tmc/TAYLOR_THIRD.npz',
            VBC=ROOT / 'vbc_comparison' / country / 'fit.npz')
        for method, path in shift_paths.items():
            with np.load(path, allow_pickle=False) as saved:
                self.field_shifts[method] = saved['field_shift'].copy()
                self.station_shifts[method] = saved['station_shift'].copy()
        self._check_identity()

    def _check_identity(self):
        n = self.n_vertices
        baseline = read_json(self.case / 'l_mq/baseline_report.json')
        tmc = read_json(self.case / 'l_mq_tmc/target_identity.json')
        vbc = read_json(ROOT / 'vbc_comparison' / self.country / 'report.json')
        complete = read_json(self.case / 'workflow/complete.json')
        for report in [self.metadata, baseline, tmc, vbc, complete]:
            if report['model_fingerprint'] != self.model_fingerprint:
                raise ValueError('Saved target fingerprint mismatch')
        if not self.summary['complete'] or not complete['complete']:
            raise ValueError('The canonical run is incomplete')
        if not self.summary['diagnostic_screen_passed']:
            raise ValueError('The canonical MCMC screen failed')
        if self.mesh_mu.shape != (self.chains, self.retained_per_chain, n):
            raise ValueError('MCMC mesh field dimensions changed')
        if self.mesh_eta.shape != self.mesh_mu.shape:
            raise ValueError('MCMC location/log-scale dimensions disagree')
        if self.xi.shape != self.mesh_mu.shape[:2]:
            raise ValueError('MCMC shape draw dimensions disagree')
        if (self.approximation_draws != 20000 or self.gaussian_seed != 0
                or self.gaussian_rng_batch != 128):
            raise ValueError('Unexpected saved Gaussian RNG protocol')

        self.shift_errors = {}
        for method in METHODS:
            shift = self.field_shifts[method]
            expected = np.column_stack((self.B @ shift[:n],
                                         self.B @ shift[n:]))
            self.shift_errors[method] = checked_error(
                expected, self.station_shifts[method], method + ' projection')

    def _source_paths(self):
        paths = [self.case / name for name in [
            'workflow/target_identity.json', 'workflow/complete.json',
            'mcmc/summary.json', 'mcmc/posterior/metadata.json',
            'mcmc/posterior/mesh_mu.npy',
            'mcmc/posterior/mesh_logsigma.npy',
            'mcmc/posterior/xi_samples.npy', 'l_mq/baseline_mq.npz',
            'l_mq/baseline_report.json', 'l_mq/shared_mq/configuration.json',
            'l_mq/shared_mq/mu.npy', 'l_mq/shared_mq/scale.npy',
            'l_mq/shared_mq/theta.npy', 'l_mq/shared_mq/xi.npy',
            'l_mq_tmc/TAYLOR_THIRD.npz',
            'l_mq_tmc/target_identity.json',
            'comparison/region_masks.npz']]
        paths += [ROOT / 'vbc_comparison' / self.country / name
                  for name in ['fit.npz', 'report.json',
                               'posterior_functionals.npz']]
        paths += [ROOT / 'mesh' / self.country / name
                  for name in ['mesh.npz', 'data.npz', 'stations.csv']]
        return paths

    def source_manifest(self):
        if self.source_identity is not None:
            return self.source_identity
        paths = self._source_paths()
        stats = {str(path.relative_to(ROOT)): dict(
            size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
            for path in paths}
        previous_path = self.cache / 'validation.json'
        previous = read_json(previous_path) if previous_path.exists() else {}
        prior = previous.get('source_identity', {})
        if prior.get('file_stats') == stats:
            hashes = prior['sha256']
        else:
            hashes = {str(path.relative_to(ROOT)): file_hash(path)
                      for path in paths}
        signature = hashlib.sha256(json.dumps(hashes, sort_keys=True)
                                    .encode()).hexdigest()
        self.source_identity = dict(model_fingerprint=self.model_fingerprint,
            file_stats=stats, sha256=hashes, signature=signature,
            all_source_files_are_canonical_read_only=True)
        return self.source_identity

    def iter_mcmc(self, batch_size=128):
        """Yield first, stop, physical mu, physical eta, xi in chain order."""
        if batch_size < 1:
            raise ValueError('Batch size must be positive')
        mu = self.mesh_mu.reshape(-1, self.n_vertices)
        eta = self.mesh_eta.reshape(-1, self.n_vertices)
        xi = self.xi.reshape(-1)
        for first in range(0, self.mcmc_draws, batch_size):
            stop = min(first + batch_size, self.mcmc_draws)
            values = mu[first:stop], eta[first:stop], xi[first:stop]
            if not all(np.isfinite(array).all() for array in values):
                raise ValueError('Nonfinite retained MCMC field/shape state')
            yield first, stop, *values

    def verify_mcmc(self):
        indices = []
        for chain in range(self.chains):
            first = chain * self.retained_per_chain
            indices.extend(range(first, first + 16))
            indices.extend(range(first + self.retained_per_chain - 16,
                                  first + self.retained_per_chain))
        indices = np.asarray(indices)
        n = self.n_vertices
        mu = self.mesh_mu.reshape(-1, n)[indices]
        eta = self.mesh_eta.reshape(-1, n)[indices]
        xi = self.xi.reshape(-1)[indices]
        station_mu = (self.B @ mu.T).T
        station_eta = (self.B @ eta.T).T
        returns = station_mu + coefficient(xi)[:, None] * np.exp(station_eta)
        errors = {}
        for field, actual in [('mu', station_mu), ('eta', station_eta),
                               ('z100', returns)]:
            path = self.case / 'comparison' / f'reference_{field}.npy'
            expected = np.load(path, mmap_mode='r')[indices]
            errors[field] = checked_error(actual, expected, 'MCMC ' + field)
        logp = np.load(self.posterior / 'log_posterior.npy', mmap_mode='r')
        if not np.isfinite(logp).all():
            raise ValueError('Nonfinite retained exact log posterior')
        return dict(passed=True, probed_states=len(indices),
            probes='First and last 16 states of every retained chain',
            maximum_absolute_errors=errors,
            all_retained_log_densities_finite=True,
            chain_major_order=True, chains=self.chains,
            retained_per_chain=self.retained_per_chain)

    def ensure_gaussian_cache(self, progress=True):
        """Replay the saved Gaussian RNG law and validate before caching."""
        if self.cache_report is not None:
            return self.cache_report

        identity = self.source_manifest()
        complete_path = self.cache / 'validation.json'
        if complete_path.exists():
            report = read_json(complete_path)
            if report['source_identity']['signature'] != identity['signature']:
                raise ValueError('Existing Gaussian cache has stale inputs')
            for name in ['mu', 'eta']:
                array = np.load(self.cache / f'{name}.npy', mmap_mode='r')
                if array.shape != (self.approximation_draws, self.n_vertices):
                    raise ValueError('Gaussian mesh cache shape mismatch')
                if file_hash(self.cache / f'{name}.npy') != report[
                        'cache_sha256'][name]:
                    raise ValueError('Gaussian mesh cache checksum mismatch')
            self.cache_report = report
            return report

        self.cache.mkdir(parents=True, exist_ok=True)
        cache_lock = (self.cache / 'build.lock').open('a')
        try:
            fcntl.flock(cache_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            cache_lock.close()
            raise RuntimeError('Gaussian cache is being built: '
                               + self.country) from None

        if progress:
            print(self.country, 'replaying saved Gaussian seed/batching',
                  flush=True)
        fit, _, _ = load_saved_fit(self.country)
        if fit.model.source.fingerprint != self.model_fingerprint:
            raise ValueError('Reconstructed Gaussian target '
                             'fingerprint differs')
        self.fit = fit
        n, draws = self.n_vertices, self.approximation_draws
        arrays = {name: np.lib.format.open_memmap(
            self.cache / f'{name}.building.npy', mode='w+', dtype=np.float64,
            shape=(draws, n)) for name in ['mu', 'eta']}
        saved = {name: np.load(self.gaussian / f'{name}.npy', mmap_mode='r')
                 for name in ['mu', 'scale', 'theta', 'xi']}
        saved['MQ_return'] = np.load(self.case / 'l_mq/MQ_z100.npy',
                                     mmap_mode='r')
        saved['TMC_return'] = np.load(self.case
            / 'l_mq_tmc/TAYLOR_THIRD_z100.npy', mmap_mode='r')
        with np.load(self.case / 'comparison/region_masks.npz') as region:
            masks = region['masks'].copy()
            region_names = region['region_names'].copy()
        with np.load(ROOT / 'vbc_comparison' / self.country
                     / 'posterior_functionals.npz') as region:
            np.testing.assert_array_equal(region_names, region['region_names'])
            vbc_average = region['VBC_average'].copy()
            vbc_maximum = region['VBC_maximum'].copy()
        errors = {name: 0. for name in [*saved, 'VBC_average', 'VBC_maximum']}

        for first, (fields, theta) in zip(range(0, draws, 128),
                fit.draw(draws, seed=self.gaussian_seed, batch_size=128)):
            stop = first + len(theta)
            mu = fields[:, :n] + self.offsets[0]
            eta = fields[:, n:] + self.offsets[1]
            xi = fit.model.source.xi_config.xi_max * np.tanh(theta[:, 4])
            arrays['mu'][first:stop] = mu
            arrays['eta'][first:stop] = eta
            loc = (self.B @ mu.T).T
            logscale = (self.B @ eta.T).T
            scale = coefficient(xi)[:, None] * np.exp(logscale)
            tmc = self.station_shifts['TAYLOR_THIRD']
            actual = dict(mu=loc, scale=scale, theta=theta, xi=xi,
                MQ_return=loc + scale,
                TMC_return=loc + tmc[:, 0] + scale * np.exp(tmc[:, 1]))
            for name, values in actual.items():
                errors[name] = max(errors[name], checked_error(
                    values, saved[name][first:stop], name))

            shift = self.station_shifts['VBC']
            returns = loc + shift[:, 0] + scale * np.exp(shift[:, 1])
            average = np.column_stack([returns[:, mask].mean(axis=1)
                                       for mask in masks])
            maximum = np.column_stack([returns[:, mask].max(axis=1)
                                       for mask in masks])
            for name, values, expected in [('VBC_average', average,
                    vbc_average), ('VBC_maximum', maximum, vbc_maximum)]:
                errors[name] = max(errors[name], checked_error(
                    values, expected[first:stop], name))
            if not np.isfinite(mu).all() or not np.isfinite(eta).all():
                raise ValueError('Nonfinite Gaussian mesh replay')
            if progress and (stop % 4096 == 0 or stop == draws):
                print(self.country, 'Gaussian replay', stop, '/', draws,
                      flush=True)

        for name, array in arrays.items():
            array.flush()
            (self.cache / f'{name}.building.npy').replace(
                self.cache / f'{name}.npy')
        report = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
            passed=True, complete=True, country=self.country,
            model_fingerprint=self.model_fingerprint,
            source_identity=identity, gaussian_seed=self.gaussian_seed,
            canonical_rng_batch_size=128, draws=draws,
            gaussian_law_untruncated=True, paired_methods=METHODS,
            mesh_fields_include_fixed_offsets=True,
            cache_sha256={name: file_hash(self.cache / f'{name}.npy')
                          for name in ['mu', 'eta']},
            all_gaussian_draws_checked_at_all_stations=True,
            maximum_absolute_replay_errors=errors,
            shift_projection_errors=self.shift_errors,
            mcmc_validation=self.verify_mcmc(),
            optimization_performed=False, samplers_advanced=False,
            canonical_outputs_modified=False,
            vbc_continuation_stable=read_json(ROOT / 'vbc_comparison'
                / self.country / 'report.json')['continuation_stable'])
        write_json(complete_path, report)
        self.cache_report = report
        cache_lock.close()
        return report

    def iter_approximations(self, batch_size=128):
        """Yield first, stop, method -> (physical mu, physical eta), xi.

        Consumer batching does not alter the replayed Gaussian RNG stream.
        All methods have exactly paired hyperparameters and innovations.
        """
        if batch_size < 1:
            raise ValueError('Batch size must be positive')
        self.ensure_gaussian_cache()
        n = self.n_vertices
        mu = np.load(self.cache / 'mu.npy', mmap_mode='r')
        eta = np.load(self.cache / 'eta.npy', mmap_mode='r')
        xi = np.load(self.gaussian / 'xi.npy', mmap_mode='r')
        for first in range(0, self.approximation_draws, batch_size):
            stop = min(first + batch_size, self.approximation_draws)
            methods = {'MQ': (mu[first:stop], eta[first:stop])}
            for name in ['TAYLOR_THIRD', 'VBC']:
                shift = self.field_shifts[name]
                methods[name] = (mu[first:stop] + shift[:n],
                                  eta[first:stop] + shift[n:])
            yield first, stop, methods, xi[first:stop]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('countries', nargs='*', choices=COUNTRIES,
                        default=COUNTRIES)
    args = parser.parse_args()
    for country in args.countries:
        adapter = DrawAdapter(country)
        report = adapter.ensure_gaussian_cache()
        print(country, 'adapter validation:', report['passed'], flush=True)


if __name__ == '__main__':
    main()
