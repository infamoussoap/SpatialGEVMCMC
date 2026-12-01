"""Verify current-target identity and MQ-only normalizers without fitting."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '2')

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package.mcmc import TriMesh


COUNTRIES = ['UK', 'France', 'Canada']
COLUMNS = {'UK': ('src_id', 'annual_max_rainfall_mm'),
           'France': ('station_id', 'annual_max_temperature_c'),
           'Canada': ('fixed_station_id', 'max_monthly_snowfall_cm')}


def read_json(path):
    return json.loads(path.read_text())


def load_npz(path):
    with np.load(path) as saved:
        return {name: saved[name].copy() for name in saved.files}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compare_array(actual, expected, rtol=1e-12, atol=1e-12):
    actual, expected = np.asarray(actual), np.asarray(expected)
    same_shape = actual.shape == expected.shape
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    difference = (float(np.max(abs(actual - expected)))
                  if same_shape and actual.size and finite else None)
    return dict(passed=bool(same_shape and finite and np.allclose(
        actual, expected, rtol=rtol, atol=atol)),
        exactly_equal=bool(np.array_equal(actual, expected)),
        actual_shape=list(actual.shape), expected_shape=list(expected.shape),
        finite=finite, maximum_absolute_difference=difference,
        relative_tolerance=rtol, absolute_tolerance=atol)


def return_coefficient(shape):
    exponent = -np.log(-np.log1p(-.01))
    return np.divide(np.expm1(exponent * shape), shape,
                     out=np.full_like(shape, exponent), where=shape != 0)


def verify_country(country):
    source = ROOT / 'results' / country
    geometry = ROOT / 'mesh' / country
    key, value = COLUMNS[country]
    files = dict(
        observations=ROOT / 'data/clean_data' / country / 'annual_maxima.csv',
        cache=geometry / 'data.npz', mesh=geometry / 'mesh.npz',
        mesh_stations=geometry / 'stations.csv',
        comparison_stations=source / 'comparison/stations.csv',
        baseline=source / 'l_mq/baseline_mq.npz',
        baseline_report=source / 'l_mq/baseline_report.json',
        normalizers=source / 'l_mq/shared_mq/mq_normalizers.npz',
        mq_functionals=source / 'comparison/posterior_functionals.npz',
        model_configuration=ROOT / 'package/_shared/configurations'
        / f'{country}_mcmc.json')
    cache = load_npz(files['cache'])
    mesh_stations = pd.read_csv(files['mesh_stations'], dtype={key: str})
    comparison = pd.read_csv(files['comparison_stations'],
                             dtype={'station_id': str})
    records = pd.read_csv(files['observations'], dtype={key: str})
    ids = mesh_stations[key].to_numpy(dtype=str)
    retained = records.loc[records[key].isin(ids)].sort_values([key, 'year'])
    lookup = {station_id: index for index, station_id in enumerate(ids)}
    indices = retained[key].map(lookup).to_numpy(dtype=np.int64)
    xy = mesh_stations[['easting_km', 'northing_km']].to_numpy(dtype=float)

    identity = dict(
        source_rows=len(records), selected_rows=len(retained),
        stations=len(ids), cache_values_shape=list(cache['values'].shape),
        cache_indices_shape=list(cache['station_index'].shape),
        cache_station_xy_shape=list(cache['station_xy'].shape),
        cache_station_ids_shape=list(cache['station_ids'].shape),
        cached_values_equal_selected_csv=bool(np.array_equal(
            cache['values'], retained[value].to_numpy())),
        cached_indices_equal_selected_csv=bool(np.array_equal(
            cache['station_index'], indices)),
        cached_station_ids_equal_mesh_order=bool(np.array_equal(
            cache['station_ids'].astype(str), ids)),
        comparison_station_ids_equal_mesh_order=bool(np.array_equal(
            comparison.station_id.to_numpy(dtype=str), ids)))
    coordinates = dict(
        cached=compare_array(cache['station_xy'], xy, rtol=0., atol=1e-12),
        comparison=compare_array(
            comparison[['easting_km', 'northing_km']].to_numpy(), xy,
            rtol=0., atol=1e-12))
    identity['passed'] = bool(all(
        value for name, value in identity.items()
        if name.startswith(('cached_', 'comparison_')))
        and all(item['passed'] for item in coordinates.values()))
    identity['coordinate_checks'] = coordinates

    baseline = load_npz(files['baseline'])
    normalizers = load_npz(files['normalizers'])
    functionals = load_npz(files['mq_functionals'])
    configuration = read_json(files['model_configuration'])
    model = configuration['model']
    mesh = TriMesh.load(files['mesh'])
    A = mesh.interpolation(xy).matrix()
    mode = baseline['field_mean']
    theta = baseline['theta_mean']
    hyper_covariance = baseline['theta_covariance']
    conditional = baseline['conditional_covariance']
    m = mesh.n_vertices
    mu = model['mu_intercept'] + A @ mode[:m]
    eta = model['logsigma_intercept'] + A @ mode[m:]
    sensitivity_mu = A @ baseline['sensitivity'][:m]
    sensitivity_eta = A @ baseline['sensitivity'][m:]
    mu_variance = conditional[:, 0, 0] + np.einsum(
        'ij,jk,ik->i', sensitivity_mu, hyper_covariance, sensitivity_mu)
    eta_variance = conditional[:, 1, 1] + np.einsum(
        'ij,jk,ik->i', sensitivity_eta, hyper_covariance, sensitivity_eta)
    eta_shape_covariance = sensitivity_eta @ hyper_covariance[:, 4]
    nodes, weights = np.polynomial.hermite.hermgauss(61)
    tilted = (theta[4] + eta_shape_covariance[:, None]
               + np.sqrt(2 * hyper_covariance[4, 4]) * nodes)
    shape = configuration['xi']['xi_max'] * np.tanh(tilted)
    gamma = (np.exp(eta + .5 * eta_variance)
              * (return_coefficient(shape) @ weights) / np.sqrt(np.pi))
    checks = dict(
        base_mu=compare_array(normalizers['base_mu'], mu),
        base_eta=compare_array(normalizers['base_eta'], eta),
        eta_sd=compare_array(normalizers['eta_sd'], np.sqrt(eta_variance)),
        gamma=compare_array(normalizers['gamma'], gamma),
        regional_sd=compare_array(normalizers['regional_sd'],
                                  functionals['MQ_average'].std(axis=0,
                                                               ddof=1)))
    if 'mu_sd' in normalizers:
        checks['mu_sd'] = compare_array(normalizers['mu_sd'],
                                        np.sqrt(mu_variance))

    region_order_equal = bool(np.array_equal(normalizers['region_names'],
                                             functionals['region_names']))
    checks['region_order'] = dict(passed=region_order_equal,
                                  names=normalizers['region_names'].tolist())
    baseline_report = read_json(files['baseline_report'])
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    projection_error = float(np.max(abs(row_sums - 1)))
    return dict(
        dataset=country,
        model_fingerprint=baseline_report['model_fingerprint'],
        passed=bool(identity['passed']
                    and all(item['passed'] for item in checks.values())),
        identity=identity, normalizer_checks=checks,
        mesh_vertices=m, mesh_triangles=len(mesh.triangles),
        interpolation_shape=list(A.shape),
        interpolation_row_sum_maximum_error=projection_error,
        mean_calculation='Fixed model offsets plus P1 projection of saved '
                         'conditional field modes',
        covariance_calculation='Conditional covariance plus J V J transpose',
        gamma_calculation='Gaussian exponential tilt including eta-zeta '
                          'covariance and 61-point Gauss-Hermite rule',
        regional_sd_calculation='ddof=1 sample SD of saved MQ averages',
        mcmc_draws_read=False, refitting_performed=False,
        source_sha256={str(path.relative_to(ROOT)): sha256(path)
                       for path in files.values()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=COUNTRIES,
                         default=COUNTRIES)
    parser.add_argument('--output', type=Path, default=ROOT
                         / 'vbc_comparison/validation/source_identity.json')
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Use an output path inside the project')

    cases = [verify_country(country) for country in args.datasets]
    report = dict(
        passed=all(case['passed'] for case in cases),
        generated_utc=datetime.now(timezone.utc).isoformat(),
        datasets=cases, mcmc_draws_read=False, refitting_performed=False,
        verification_script_sha256=sha256(Path(__file__).resolve()))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    for case in cases:
        print(case['dataset'], 'source and MQ normalizers:', case['passed'])
    print('Saved', output)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
