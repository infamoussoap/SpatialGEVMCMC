"""Estimate fixed spatial prior centers from the exact selected maxima.

Fit one constant-parameter GEV per country by maximum likelihood, weighting
each retained station-year equally. The spatial model and configuration
files are not modified. The fitted pooled shape is a nuisance parameter;
only location and log scale become candidate spatial prior centers.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '2')
os.environ.setdefault('JAX_ENABLE_X64', 'true')

import numpy as np
import scipy
from scipy.stats import genextreme


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.paths import target_paths
from package._shared.targets import file_hash, load_target


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def array_hash(values):
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode())
    digest.update(json.dumps(values.shape).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def load_fitter():
    path = ROOT / 'data/scripts/France/fit_pooled_gev.py'
    spec = importlib.util.spec_from_file_location('pooled_gev_helper', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def independent_logpdf(values, mu, sigma, xi):
    z = (values - mu) / sigma
    if abs(xi) < 1e-10:
        return -np.log(sigma) - z - np.exp(-z)

    support = 1 + xi * z
    if np.min(support) <= 0:
        raise ValueError('Pooled solution violates observed-data support')

    exponent = np.log1p(xi * z) / xi
    return -np.log(sigma) - (1 + xi) * exponent - np.exp(-exponent)


def fit_country(country, helper, helper_path, output):
    started = time.perf_counter()
    model, audit, settings = load_target(country)
    values = np.asarray(model.data.values, dtype=float)
    paths = target_paths(ROOT, country)
    config_folder = ROOT / 'package/_shared/configurations'
    old_offsets = dict(mu_intercept=float(model.intercepts[0]),
                       logsigma_intercept=float(model.intercepts[1]))
    provenance = dict(
        selected_values_sha256=array_hash(values),
        selected_station_index_sha256=array_hash(model.data.station_index),
        selected_station_ids_sha256=hashlib.sha256(json.dumps(
            model.data.station_ids).encode()).hexdigest(),
        source_csv=str(paths['source_csv'].relative_to(ROOT)),
        source_csv_sha256=file_hash(paths['source_csv']),
        mesh_sha256=file_hash(paths['mesh']),
        stations_sha256=file_hash(paths['stations']),
        original_model_fingerprint=model.fingerprint,
        old_offsets=old_offsets,
        configuration_sha256={name: file_hash(config_folder / name)
            for name in [f'{country}_mcmc.json', f'{country}_l_mq.json']})
    path = output / f'{country}.json'
    if path.exists():
        previous = json.loads(path.read_text())
        # Spatial prior centers do not enter the pooled likelihood.
        # Retain their original provenance without making cache reuse
        # depend on the offsets this fit is intended to replace.
        keys = ['selected_values_sha256', 'selected_station_index_sha256',
                'selected_station_ids_sha256', 'source_csv_sha256']
        same_data = all(previous['provenance'].get(key) == provenance[key]
                        for key in keys)
        same_fitter = (previous['software']['fitter_sha256']
                       == file_hash(helper_path))
        specification = previous['specification']
        same_specification = (
            specification['shape_search_bounds'] == [-.95, 2.]
            and specification['shape_start_values'] == [-.3, 0., .2]
            and specification['weighting'] == (
                'Each retained observed station-year has weight one'))
        if not (same_data and same_fitter and same_specification):
            raise ValueError('Preserve pooled fit for different inputs: '
                             + str(path))

        return previous

    print(f'{country}: fitting {len(values):,} selected maxima', flush=True)
    fitting_started = time.perf_counter()
    fitted = helper.fit_gev(values, multiple=True)
    fitting_s = time.perf_counter() - fitting_started
    mu, sigma, xi = fitted['mu_c'], fitted['sigma_c'], fitted['xi']
    scipy_logpdf = genextreme.logpdf(values, -xi, loc=mu, scale=sigma)
    explicit = independent_logpdf(values, mu, sigma, xi)
    density_error = float(np.max(abs(scipy_logpdf - explicit)))
    likelihood_error = abs(float(explicit.sum()) - fitted['log_likelihood'])
    np.testing.assert_allclose(explicit, scipy_logpdf, rtol=1e-11,
                               atol=1e-11)
    np.testing.assert_allclose(explicit.sum(), fitted['log_likelihood'],
                               rtol=1e-12, atol=1e-7)
    assert len(values) == audit['observed_maxima']
    assert fitted['n_observations'] == len(values)
    assert fitted['optimizer_success']
    assert fitted['gradient_max_abs_mean_nll'] < 1e-5
    assert fitted['minimum_support'] > 0

    record = dict(
        dataset=country, completed_utc=datetime.now(timezone.utc).isoformat(),
        fit=dict(mu=mu, sigma=sigma, xi=xi,
                 log_sigma=float(np.log(sigma)),
                 log_likelihood=fitted['log_likelihood']),
        candidate_offsets=dict(mu_intercept=mu,
                               logsigma_intercept=float(np.log(sigma))),
        specification=dict(
            model='Constant location, scale and shape pooled GEV',
            observations='load_target(country).data.values',
            weighting='Each retained observed station-year has weight one',
            likelihood='Exact supported GEV likelihood; no continuation',
            estimation='Constrained multistart maximum likelihood',
            shape_search_bounds=[-.95, 2.],
            shape_bound_check='Accepted optimum strictly inside bounds',
            shape_start_values=[-.3, 0., .2],
            spatial_shape_prior_changed=False,
            response_units=settings['model']['response_units'],
            stations=model.n_stations, observed_maxima=len(values),
            valid_zero_values_retained=int(np.sum(values == 0)),
            preprocessing=audit.get('selection')),
        diagnostics=dict(
            optimizer_success=fitted['optimizer_success'],
            gradient_max_abs_standardized_mean_nll=fitted[
                'gradient_max_abs_mean_nll'],
            minimum_support=fitted['minimum_support'],
            n_starts=fitted['n_starts'],
            n_valid_starts=fitted['n_valid_starts'],
            optimizer_iterations=fitted['optimizer_iterations'],
            scipy_shape_c=-xi,
            independent_logpdf_max_abs_error=density_error,
            independent_log_likelihood_abs_error=likelihood_error,
            all_observations_finite=bool(np.isfinite(values).all())),
        provenance=provenance,
        software=dict(python=platform.python_version(), numpy=np.__version__,
                      scipy=scipy.__version__,
                      fitter=str(helper_path.relative_to(ROOT)),
                      fitter_sha256=file_hash(helper_path),
                      runner_sha256=file_hash(Path(__file__).resolve())),
        timing=dict(pooled_fit_s=fitting_s,
                    target_load_and_fit_s=time.perf_counter() - started),
        configuration_files_modified=False)
    write_json(path, record)
    print(json.dumps(dict(dataset=country, **record['candidate_offsets'],
                          pooled_xi=xi, fitting_s=fitting_s)), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', default=['UK', 'France',
                        'Canada'], choices=['UK', 'France', 'Canada'])
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'data/provenance/pooled_gev')
    args = parser.parse_args()
    helper, helper_path = load_fitter()
    results = [fit_country(country, helper, helper_path, args.output)
               for country in args.datasets]
    write_json(args.output / 'summary.json', dict(
        complete=True, country_order=args.datasets,
        fits={row['dataset']: dict(candidate_offsets=row['candidate_offsets'],
                                  pooled_fit=row['fit']) for row in results},
        spatial_shape_prior_changed=False,
        configuration_files_modified=False))


if __name__ == '__main__':
    main()
