"""Fit joint VBC on fixed paper targets and check numerical sensitivity."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '2')
os.environ.setdefault('JAX_ENABLE_X64', 'true')
os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/lrgev-vbc-numba')

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.io import write_json
from package._shared.targets import load_saved_fit
from package.l_mq_vbc import SparseVariationalCorrection
from package.l_mq_vbc.support import gaussian_support_probabilities


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_fit(folder, result, configuration):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / 'fit.npz', field_shift=result.field_shift,
                        station_shift=result.station_shift)
    write_json(folder / 'report.json', dict(result.report,
                                           configuration=configuration))


def fit_setting(fit, covariance, folder, initial, order, width, limit,
                tolerance, maxiter, initial_name):
    configuration = dict(quadrature_order=order, continuation_width=width,
                         penalty=1., exponential_limit=limit,
                         tolerance=tolerance, maxiter=maxiter,
                         initial=initial_name)
    if (folder / 'fit.npz').exists():
        report = read_json(folder / 'report.json')
        if report['configuration'] != configuration:
            raise ValueError('Saved configuration differs: ' + str(folder))
        with np.load(folder / 'fit.npz') as saved:
            shift = saved['field_shift'].copy()
            stations = saved['station_shift'].copy()
        return dict(field_shift=shift, station_shift=stations, report=report,
                    folder=folder)

    print(f'Fitting GH{order}, width={width}, cutoff={limit}, '
          f'initial={initial_name}', flush=True)
    problem = SparseVariationalCorrection(
        fit.model, fit.theta_mean, fit.field_mean, covariance,
        quadrature_order=order, continuation_width=width,
        exponential_limit=limit)
    result = problem.fit(initial=initial, maxiter=maxiter,
                         tolerance=tolerance, progress=True)
    save_fit(folder, result, configuration)
    return dict(field_shift=result.field_shift,
                station_shift=result.station_shift, report=result.report,
                folder=folder)


def shift_difference(first, second, covariance, normalizers):
    delta = second - first
    station_sd = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
    standardized = delta / station_sd
    gamma = normalizers['gamma']
    return_delta = delta[:, 0] + gamma * (
        np.exp(second[:, 1]) - np.exp(first[:, 1]))
    masks = normalizers['region_masks']
    regional = np.array([return_delta[mask].mean() for mask in masks])
    regional /= normalizers['regional_sd']
    field_maximum = np.max(abs(standardized), axis=0)
    return dict(mu_max_abs_conditional_sd=float(field_maximum[0]),
                eta_max_abs_conditional_sd=float(field_maximum[1]),
                mu_rms_conditional_sd=float(np.sqrt(np.mean(
                    standardized[:, 0]**2))),
                eta_rms_conditional_sd=float(np.sqrt(np.mean(
                    standardized[:, 1]**2))),
                regional_average_max_abs_mq_sd=float(abs(regional).max()))


def agreement_passes(metrics, tolerance):
    fields = ['mu_max_abs_conditional_sd', 'eta_max_abs_conditional_sd',
              'regional_average_max_abs_mq_sd']
    return all(metrics[field] <= tolerance for field in fields)


def conditional_support(fit, covariance, station_shift, folder):
    model = fit.model
    means = model.parameters(fit.field_mean, fit.theta_mean)[:, :2]
    observations = np.asarray(model.source.data.station_index)
    values = np.asarray(model.source.data.values)
    minimum = np.full(len(means), np.inf)
    maximum = np.full(len(means), -np.inf)
    np.minimum.at(minimum, observations, values)
    np.maximum.at(maximum, observations, values)
    xi = float(model.source.xi_config.xi_max * np.tanh(fit.theta_mean[4]))
    tmc = np.load(ROOT / 'results' / folder.name
                  / 'l_mq_tmc/TAYLOR_THIRD.npz')['station_shift']
    rows = {'station_id': model.source.data.station_ids}
    for name, shift in [('MQ', np.zeros_like(means)),
                         ('VBC', station_shift), ('TMC', tmc)]:
        probabilities = []
        for order in [61, 81]:
            probabilities.append(gaussian_support_probabilities(
                means[:, 0] + shift[:, 0], means[:, 1] + shift[:, 1],
                covariance, xi, minimum, maximum, order=order))
        rows[name + '_support_failure_probability'] = probabilities[-1]
        rows[name + '_quadrature_difference'] = abs(
            probabilities[1] - probabilities[0])
    pd.DataFrame(rows).to_csv(folder / 'conditional_support.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['UK', 'France', 'Canada'])
    parser.add_argument('--orders', nargs='+', type=int, default=[17, 25, 33])
    parser.add_argument('--tolerance', type=float, default=1e-5)
    parser.add_argument('--agreement-tolerance', type=float, default=.02)
    parser.add_argument('--maxiter', type=int, default=100)
    parser.add_argument('--skip-continuation-checks', action='store_true')
    args = parser.parse_args()
    orders = sorted(set(args.orders))
    if len(orders) < 2 or min(orders) < 2:
        raise ValueError('Supply at least two quadrature orders')

    started = time.perf_counter()
    folder = ROOT / 'vbc_comparison' / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    case = ROOT / 'results' / args.dataset
    print('Loading the verified saved target:', args.dataset, flush=True)
    fit, covariance, arrays = load_saved_fit(args.dataset)
    report = read_json(case / 'l_mq/baseline_report.json')
    fingerprint = fit.model.source.fingerprint
    assert fingerprint == report['model_fingerprint']
    stations = pd.read_csv(case / 'comparison/stations.csv',
                           dtype={'station_id': str})
    np.testing.assert_array_equal(stations.station_id,
                                  fit.model.source.data.station_ids)
    with np.load(case / 'l_mq/shared_mq/mq_normalizers.npz') as saved:
        normalizers = dict(saved)
    tmc = np.load(case / 'l_mq_tmc/TAYLOR_THIRD.npz')['field_shift']
    source_files = [case / 'l_mq' / name for name in [
        'baseline_mq.npz', 'baseline_report.json', 'configuration.json',
        'input_audit.json']]
    source_files += [case / 'l_mq_tmc/TAYLOR_THIRD.npz',
                     case / 'comparison/stations.csv',
                     ROOT / 'data/input_manifest.json',
                     ROOT / 'data/provenance/pooled_gev'
                     / f'{args.dataset}.json',
                     Path(__file__).resolve()]
    source_files += sorted((ROOT / 'package/l_mq_vbc').glob('*.py'))
    hashes = {str(path.relative_to(ROOT)): sha256(path)
              for path in source_files}
    configuration = dict(
        dataset=args.dataset, model_fingerprint=fingerprint,
        started_utc=datetime.now(timezone.utc).isoformat(),
        correction='full_rank_joint_mu_eta_fixed_covariance',
        quadrature_orders=orders, continuation_width=.02, penalty=1.,
        exponential_limit=20., gradient_tolerance=args.tolerance,
        agreement_tolerance=args.agreement_tolerance,
        initializations=['zero', 'tmc'],
        fit_selection='Converged lowest objective at first order; then '
                      'warm starts through prescribed quadrature orders',
        continuation_checks=not args.skip_continuation_checks,
        input_sha256=hashes, covariance_updated=False,
        hyperparameters_updated=False, offsets_refitted_by_vbc=False,
        offsets=list(fit.model.source.intercepts),
        offset_source='data/provenance/pooled_gev/' + args.dataset + '.json',
        mcmc_used_for_fitting=False)
    configuration_path = folder / 'configuration.json'
    if configuration_path.exists():
        previous = read_json(configuration_path)
        if previous['input_sha256'] != hashes:
            raise RuntimeError('Preserve fits with different source hashes')
    write_json(configuration_path, configuration)
    np.savez_compressed(folder / 'baseline.npz', **arrays)

    first_order = orders[0]
    starts = []
    for name, initial in [('zero', np.zeros_like(tmc)), ('tmc', tmc)]:
        starts.append(fit_setting(
            fit, covariance, folder / 'quadrature' / f'order_{first_order}'
            / name, initial, first_order, .02, 20., args.tolerance,
            args.maxiter, name))
    converged = [item for item in starts if item['report']['converged']]
    candidates = converged or starts
    best = min(candidates, key=lambda item: item['report']['final_objective'])
    fits = [best]
    comparisons = []
    for order in orders[1:]:
        current = fit_setting(
            fit, covariance, folder / 'quadrature' / f'order_{order}',
            best['field_shift'], order, .02, 20., args.tolerance,
            args.maxiter, 'preceding_order')
        metrics = shift_difference(best['station_shift'],
                                   current['station_shift'], covariance,
                                   normalizers)
        comparisons.append(dict(first=best['report']['quadrature_order'],
                                 second=order, metrics=metrics,
                                 passed=agreement_passes(
                                     metrics, args.agreement_tolerance)))
        print('Quadrature agreement:', comparisons[-1], flush=True)
        fits.append(current)
        best = current

    sensitivities = []
    if not args.skip_continuation_checks:
        sensitivity_order = orders[-1]
        for name, width, limit in [('half_width', .01, 20.),
                                   ('double_width', .04, 20.),
                                   ('cutoff_15', .02, 15.),
                                   ('cutoff_25', .02, 25.)]:
            current = fit_setting(
                fit, covariance, folder / 'continuation' / name,
                best['field_shift'], sensitivity_order, width, limit,
                args.tolerance, args.maxiter, 'primary_fit')
            metrics = shift_difference(best['station_shift'],
                                       current['station_shift'], covariance,
                                       normalizers)
            sensitivities.append(dict(
                setting=name, report=current['report'], metrics=metrics,
                passed=bool(current['report']['converged']
                            and agreement_passes(
                                metrics, args.agreement_tolerance))))
            print('Continuation sensitivity:', name, metrics, flush=True)

    for name in ['fit.npz', 'report.json']:
        shutil.copy2(best['folder'] / name, folder / name)
    final = dict(best['report'], dataset=args.dataset,
                 model_fingerprint=fingerprint,
                 selected_quadrature_order=orders[-1],
                 selection='Highest prescribed order; no MCMC selection',
                 quadrature_comparisons=comparisons,
                 numerical_reliable=bool(
                     all(item['report']['converged'] for item in fits)
                     and comparisons[-1]['passed']),
                 continuation_sensitivity=sensitivities,
                 continuation_stable=(all(item['passed']
                                          for item in sensitivities)
                                      if sensitivities else None),
                 initial_fits=[item['report'] for item in starts],
                 covariance_updated=False, hyperparameters_updated=False,
                 mcmc_used_for_fitting=False,
                 total_fit_and_checks_s=time.perf_counter() - started,
                 source_input_sha256=hashes)
    write_json(folder / 'report.json', final)
    conditional_support(fit, covariance, best['station_shift'], folder)
    for path, digest in hashes.items():
        if sha256(ROOT / path) != digest:
            raise RuntimeError('Source changed during fit: ' + path)
    write_json(folder / 'complete.json', dict(
        complete=True, converged=final['converged'],
        numerical_reliable=final['numerical_reliable'],
        continuation_stable=final['continuation_stable']))
    print(args.dataset, 'complete:', final['converged'],
          'quadrature stable:', final['numerical_reliable'], flush=True)


if __name__ == '__main__':
    main()
