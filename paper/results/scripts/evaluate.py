"""Evaluate fresh L-MQ/TMC runs against matching retained MCMC states.

The assessment functions are ported from the paper's France evaluation;
the dataset paths and predefined region selection are generalized here.
"""
import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.paths import normalize_dataset, target_paths
from package._shared.targets import load_saved_fit, load_target
from package._shared import distribution_metrics as metrics


METHODS = ('MQ', 'TAYLOR_THIRD')
DATASET = CASE = HERE = MQ = TMC = None
SEED, DRAWS, CHAINS, RETAINED = 0, 20000, 5, 5000
BLOCK, REPLICATES = 250, 200


def write_json(path, record):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()

        raise TypeError(type(value).__name__)

    Path(path).write_text(json.dumps(record, indent=2, default=convert,
                                     allow_nan=False) + '\n')


def log(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


def coefficient(xi):
    g = -np.log(-np.log1p(-.01))
    xi = np.asarray(xi)
    return np.divide(np.expm1(g * xi), xi, out=np.full_like(xi, g),
                     where=xi != 0)


def memmap(path, shape):
    return np.lib.format.open_memmap(path, mode='w+', dtype=np.float64,
                                     shape=shape)


def analytic_moments(model, fit, baseline):
    n = model.n_vertices
    B = model.B
    mu = B @ fit.field_mean[:n] + model.intercepts[0]
    eta = B @ fit.field_mean[n:] + model.intercepts[1]
    Jmu = B @ fit.sensitivity[:n]
    Jeta = B @ fit.sensitivity[n:]
    covariance = baseline['conditional_covariance']
    variance = np.array([covariance[:, j, j] + np.einsum(
        'ij,jk,ik->i', J, fit.theta_covariance, J)
        for j, J in enumerate((Jmu, Jeta))])
    nodes, weights = np.polynomial.hermite.hermgauss(61)
    tilted = (fit.theta_mean[4]
              + (Jeta @ fit.theta_covariance[:, 4])[:, None]
              + np.sqrt(2 * fit.theta_covariance[4, 4]) * nodes)
    gamma = (np.exp(eta + .5 * variance[1])
             * (coefficient(.5 * np.tanh(tilted)) @ weights)
             / np.sqrt(np.pi))
    means = {'MQ': np.array([mu, eta, mu + gamma])}
    shift = np.load(TMC / 'TAYLOR_THIRD.npz')['station_shift']
    means['TAYLOR_THIRD'] = np.array([
        mu + shift[:, 0], eta + shift[:, 1],
        mu + shift[:, 0] + gamma * np.exp(shift[:, 1])])
    return means, np.sqrt(variance), gamma, shift


def regional_draws(values, masks):
    average = np.column_stack([values[:, mask].mean(axis=1)
                               for mask in masks])
    maximum = np.column_stack([values[:, mask].max(axis=1)
                               for mask in masks])
    counts = np.zeros((values.shape[1], len(masks)), dtype=float)
    ties = np.zeros(len(masks), dtype=np.int64)
    for column, mask in enumerate(masks):
        ids = np.flatnonzero(mask)
        part = values[:, mask]
        winners = part == maximum[:, column, None]
        multiplicity = winners.sum(axis=1)
        counts[ids, column] = (winners / multiplicity[:, None]).sum(axis=0)
        ties[column] = np.count_nonzero(multiplicity > 1)

    return average, maximum, counts, ties


def draw_approximations(model, fit, regions, chosen, means, sd, gamma, shift):
    folder = MQ / 'shared_mq'
    folder.mkdir(exist_ok=True)
    n, m = model.n_stations, model.n_vertices
    mu = memmap(folder / 'mu.npy', (DRAWS, n))
    scale = memmap(folder / 'scale.npy', (DRAWS, n))
    theta = memmap(folder / 'theta.npy', (DRAWS, 5))
    xi = memmap(folder / 'xi.npy', (DRAWS,))
    local = {name + '_' + field: np.empty((DRAWS, len(chosen)))
             for name in METHODS for field in ('mu', 'eta')}
    for first, (fields, hyper) in zip(range(0, DRAWS, 128),
        fit.draw(DRAWS, seed=SEED, batch_size=128)):
        stop = first + len(hyper)
        loc = (model.B @ fields[:, :m].T).T + model.intercepts[0]
        eta = (model.B @ fields[:, m:].T).T + model.intercepts[1]
        shape = model.xi_config.xi_max * np.tanh(hyper[:, 4])
        mu[first:stop], theta[first:stop], xi[first:stop] = loc, hyper, shape
        scale[first:stop] = coefficient(shape)[:, None] * np.exp(eta)
        local['MQ_mu'][first:stop] = loc[:, chosen]
        local['MQ_eta'][first:stop] = eta[:, chosen]
        local['TAYLOR_THIRD_mu'][first:stop] = (loc[:, chosen]
                                               + shift[chosen, 0])
        local['TAYLOR_THIRD_eta'][first:stop] = (eta[:, chosen]
                                                + shift[chosen, 1])

    for array in (mu, scale, theta, xi):
        array.flush()

    masks = list(regions.values())
    draws, functionals = {}, {}
    for method in METHODS:
        path = (MQ if method == 'MQ' else TMC) / (method + '_z100.npy')
        target = memmap(path, (DRAWS, n))
        for first in range(0, n, 64):
            stop = min(first + 64, n)
            values = mu[:, first:stop] + scale[:, first:stop]
            if method != 'MQ':
                values = (mu[:, first:stop] + shift[first:stop, 0]
                          + scale[:, first:stop]
                          * np.exp(shift[first:stop, 1]))
            target[:, first:stop] = values

        target.flush()
        draws[method] = target
        average, maximum, counts, ties = regional_draws(target, masks)
        functionals[method + '_average'] = average
        functionals[method + '_maximum'] = maximum
        functionals[method + '_attainment_counts'] = counts
        functionals[method + '_maximum_tie_counts'] = ties

    np.savez_compressed(HERE / 'posterior_functionals.npz',
                        region_names=list(regions), **functionals)
    np.savez(folder / 'mq_normalizers.npz', base_mu=means['MQ'][0],
        base_eta=means['MQ'][1], gamma=gamma, eta_sd=sd[1],
        station_return_sd=draws['MQ'].std(axis=0, ddof=1),
        regional_sd=functionals['MQ_average'].std(axis=0, ddof=1),
        region_names=list(regions), region_masks=np.stack(masks))
    write_json(folder / 'configuration.json', dict(draws=DRAWS, seed=SEED,
        batch_size=128, station_batch=64, n_vertices=m,
        regions=list(regions), quantile_method='inverted_cdf',
        scale_file='c_100(xi) times exp(log_sigma), not physical sigma',
        gaussian_law_untruncated=True, paired_TMC_translation=True))
    write_json(HERE / 'maximum_tie_convention.json', dict(
        convention='Equal fractional credit among exact maximizers',
        maximum_values_unchanged=True, station_locations_unchanged=True))
    return draws, functionals, local


def draw_reference(model, regions, chosen):
    verified = json.loads((CASE / 'completion_verification.json').read_text())
    assert verified['complete'] and verified['retained_per_chain'] == RETAINED
    count, n = CHAINS * RETAINED, model.n_stations
    mu = memmap(HERE / 'reference_mu.npy', (count, n))
    eta = memmap(HERE / 'reference_eta.npy', (count, n))
    returns = memmap(HERE / 'reference_z100.npy', (count, n))
    nodal = [np.load(CASE / 'posterior' / name, mmap_mode='r').reshape(
        count, model.n_vertices) for name in ('mesh_mu.npy',
                                             'mesh_logsigma.npy')]
    xi = np.load(CASE / 'posterior/xi_samples.npy').reshape(count)
    for first in range(0, count, 256):
        stop = min(first + 256, count)
        # Saved nodal arrays already include the fixed field intercepts.
        mu[first:stop] = (model.B @ nodal[0][first:stop].T).T
        eta[first:stop] = (model.B @ nodal[1][first:stop].T).T
        returns[first:stop] = (mu[first:stop]
            + coefficient(xi[first:stop])[:, None] * np.exp(eta[first:stop]))

    fields = (mu, eta, returns)
    for array in fields:
        array.flush()
        assert np.isfinite(array).all()

    means = np.array([field.mean(axis=0) for field in fields])
    variances = np.array([field.var(axis=0, ddof=1) for field in fields])
    average, maximum, counts, ties = regional_draws(returns,
                                                  list(regions.values()))
    reference = dict(means=means, variances=variances,
        regional_average=average, regional_maximum=maximum,
        maximum_counts=counts, maximum_tie_counts=ties,
        region_names=np.asarray(list(regions)), chains=CHAINS, draws=RETAINED)
    np.savez_compressed(HERE / 'reference_functionals.npz', **reference)
    local = dict(MCMC_mu=np.array(mu[:, chosen]),
                 MCMC_eta=np.array(eta[:, chosen]))
    return fields, reference, local


def batch_mcse(values):
    values = np.asarray(values, dtype=float)
    batches = values.reshape(CHAINS, RETAINED // BLOCK, BLOCK,
                             *values.shape[1:]).mean(axis=2)
    within = np.sqrt(np.var(batches, axis=1, ddof=1).mean(axis=0)
                     / (CHAINS * (RETAINED // BLOCK)))
    between = batches.mean(axis=1).std(axis=0, ddof=1) / np.sqrt(CHAINS)
    return np.maximum(within, between)


def station_accuracy(stations, means, sd, draws, reference, target):
    rows = []
    standard = np.sqrt(reference['variances'])
    for method in METHODS:
        for index in range(len(stations)):
            values = np.asarray(draws[method][:, index])
            ref = np.asarray(target[:, index])
            low, median, high = np.quantile(values, [.025, .5, .975],
                                            method='inverted_cdf')
            rlow, rhigh = np.quantile(ref, [.025, .975],
                                      method='inverted_cdf')
            below, above = ref < low, ref > high
            row = stations.iloc[index].to_dict()
            row.update(dataset=DATASET, method=method,
                sd_ratio=values.std(ddof=1) / standard[2, index],
                lower_025=low, median=median, upper_975=high,
                mcmc_lower_025=rlow, mcmc_upper_975=rhigh,
                relative_lower_error=(low - rlow) / rlow,
                relative_upper_error=(high - rhigh) / rhigh,
                lower_tail_content=below.mean(),
                upper_tail_content=above.mean(),
                interval_content=1 - below.mean() - above.mean(),
                lower_tail_mcse_mcmc=batch_mcse(below),
                upper_tail_mcse_mcmc=batch_mcse(above),
                w1_standardized=wasserstein_distance(values, ref)
                    / standard[2, index],
                q025_standardized_error=(low - rlow) / standard[2, index],
                q975_standardized_error=(high - rhigh) / standard[2, index],
                location_sd_ratio=sd[0, index] / standard[0, index])
            for field, label in enumerate(('mu', 'eta', 'return')):
                row[label + '_mean'] = means[method][field, index]
                row['mcmc_' + label + '_mean'] = reference['means'][field,
                                                                         index]
                difference = (means[method][field, index]
                              - reference['means'][field, index])
                row[label + '_standardized_error'] = (
                    difference / standard[field, index])
            rows.append(row)

        frame = pd.DataFrame(rows[-len(stations):])
        frame.to_csv(HERE / (method + '_station_accuracy.csv'), index=False)
        log('Station comparisons complete: ' + method)

    return pd.DataFrame(rows)


def regional_accuracy(regions, means, functionals, reference, metrics):
    rows, configurations = [], {}
    for functional in ('average', 'maximum'):
        for column, (region, mask) in enumerate(regions.items()):
            target = reference['regional_' + functional][:, column]
            samples = {name: functionals[name + '_' + functional][:, column]
                       for name in METHODS}
            bootstrap = metrics.paired_distance_uncertainty(
                samples, target, chains=CHAINS, replicates=REPLICATES,
                block_size=BLOCK, seed=SEED + column,
                return_replicates=True)
            configurations[functional + ':' + region] = bootstrap[
                'configuration']
            for method, values in samples.items():
                mean = (means[method][2, mask].mean()
                        if functional == 'average' else values.mean())
                row = metrics.distribution_comparison(values, target,
                                                        exact_mean=mean)
                below = target < row['lower_95']
                above = target > row['upper_95']
                row.update(dataset=DATASET, method=method, region=region,
                    functional=functional,
                    lower_tail_content=below.mean(),
                    upper_tail_content=above.mean(),
                    lower_tail_mcse_mcmc=batch_mcse(below),
                    upper_tail_mcse_mcmc=batch_mcse(above),
                    interval_content_mcse_mcmc=batch_mcse(~(below | above)),
                    q025_standardized_error=(row['lower_95']
                        - row['mcmc_lower_95']) / row['mcmc_sd'],
                    q975_standardized_error=(row['upper_95']
                        - row['mcmc_upper_95']) / row['mcmc_sd'],
                    mean_estimator='analytic Gaussian exponential tilt'
                        if functional == 'average' else 'empirical mean')
                entry = bootstrap['methods'][method]
                for name, short in (('w1_standardized', 'W1'),
                    ('cdf_distance', 'K'), ('sd_ratio', 'SD_ratio')):
                    for suffix in ('mcse', 'ci_lower', 'ci_upper'):
                        row[short + '_' + suffix] = entry[name + '_' + suffix]
                if method != 'MQ':
                    entry = bootstrap['paired_changes'][method]
                    for name, short in (('w1_standardized', 'W1'),
                        ('cdf_distance', 'K'), ('sd_ratio', 'SD_ratio')):
                        row['delta_vs_mq_' + short] = entry['delta_' + name]
                        for suffix in ('mcse', 'ci_lower', 'ci_upper'):
                            row['delta_vs_mq_' + short + '_' + suffix] = entry[
                                'delta_' + name + '_' + suffix]
                rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / 'regional_accuracy.csv', index=False)
    write_json(HERE / 'bootstrap_configuration.json', configurations)
    return frame


def null_summary(values, observed):
    lower, upper = np.quantile(values, [.025, .975])
    return dict(null_mean=values.mean(), null_sd=values.std(ddof=1),
        null_mean_mcse=values.std(ddof=1) / np.sqrt(len(values)),
        null_q025=lower, null_q975=upper, null_median=np.median(values),
        observed=observed, observed_to_null_mean=observed / values.mean(),
        null_fraction_ge_observed=(values >= observed).mean())


def field_precision(fields, reference, means):
    batches = np.array([np.asarray(field).reshape(
        CHAINS, RETAINED // BLOCK, BLOCK, -1).mean(axis=2)
        for field in fields[:2]]).transpose(1, 2, 0, 3)
    count, n = batches.shape[1], batches.shape[-1]
    rng = np.random.default_rng(SEED)
    coefficients = np.empty((REPLICATES, CHAINS, count))
    for replicate in range(REPLICATES):
        for chain in range(CHAINS):
            ids = rng.integers(count, size=count)
            coefficients[replicate, chain] = (
                np.bincount(ids, minlength=count) / (CHAINS * count)
                - 1 / (CHAINS * count))

    noise = (coefficients.reshape(REPLICATES, -1)
             @ batches.reshape(CHAINS * count, -1)).reshape(
                 REPLICATES, 2, n)
    standard = np.sqrt(reference['variances'][:2])
    noise /= standard
    mcse = np.array([batch_mcse(field) for field in fields[:2]])
    rows, null_rows = [], []
    for field, label in enumerate(('mu', 'eta')):
        errors = {name: (means[name][field] - reference['means'][field])
                        / standard[field] for name in METHODS}
        bootstrap = {name: abs(error[None] - noise[:, field]).mean(axis=1)
                     for name, error in errors.items()}
        change = bootstrap['TAYLOR_THIRD'] - bootstrap['MQ']
        lower, upper = np.quantile(change, [.025, .975])
        precision = mcse[field] / standard[field]
        for method, error in errors.items():
            row = dict(dataset=DATASET, method=method, field=label,
                signed=error.mean(), mae=abs(error).mean(),
                q95_abs=np.quantile(abs(error), .95),
                maximum_abs=abs(error).max(),
                fraction_negative=(error < 0).mean(),
                reference_mcse_median=np.median(precision),
                reference_mcse_q95=np.quantile(precision, .95),
                reference_mcse_max=precision.max(),
                network_signed_error_mcse=noise[:, field].mean(axis=1).std(
                    ddof=1),
                mae_bootstrap_mcse=bootstrap[method].std(ddof=1),
                paired_mae_change_mcse=change.std(ddof=1),
                paired_mae_change_lower=lower,
                paired_mae_change_upper=upper)
            rows.append(row)
            null_rows.append(dict(dataset=DATASET, method=method,
                field=label, signed_error=row['signed'],
                signed_error_mcse=row['network_signed_error_mcse'],
                observed_mae=row['mae'],
                mean_standardized_mcse=precision.mean(),
                median_standardized_mcse=np.median(precision),
                gaussian_zero_mae_mean_mcse=np.sqrt(2 / np.pi)
                    * precision.mean(),
                gaussian_typical_absolute_error_median_mcse=np.sqrt(2 / np.pi)
                    * np.median(precision),
                batch_null_signed_sd=noise[:, field].mean(axis=1).std(ddof=1),
                **null_summary(abs(noise[:, field]).mean(axis=1), row['mae'])))

    pd.DataFrame(rows).to_csv(HERE / 'field_mean_precision.csv', index=False)
    (HERE / 'noise').mkdir(exist_ok=True)
    pd.DataFrame(null_rows).to_csv(HERE / 'noise/mean_benchmarks.csv',
                                 index=False)
    np.savez_compressed(HERE / 'reference_batches.npz',
        field_batch_means=batches, mcse=mcse, sd=standard,
        block_size=BLOCK)
    np.savez_compressed(HERE / 'noise/mean_noise_replicates.npz',
        mae=abs(noise).mean(axis=2), signed=noise.mean(axis=2),
        fields=['mu', 'eta'])


def regional_noise(functionals, reference, accuracy, regions, metrics):
    rows, arrays = [], {}
    pools = {'MQ_IID': 'MQ', 'TMC_IID': 'TAYLOR_THIRD',
             'REFERENCE_BLOCK': 'MCMC'}
    for law, name in pools.items():
        size = CHAINS * RETAINED if name == 'MCMC' else DRAWS
        rng = np.random.default_rng(SEED)
        weights = np.empty((REPLICATES, size))
        for replicate in range(REPLICATES):
            left = rng.integers(size, size=DRAWS)
            right = (metrics.chain_block_indices(size, CHAINS, BLOCK, rng)
                     if name == 'MCMC' else
                     rng.integers(size, size=CHAINS * RETAINED))
            weights[replicate] = (np.bincount(left, minlength=size) / DRAWS
                - np.bincount(right, minlength=size) / (CHAINS * RETAINED))

        for functional in ('average', 'maximum'):
            values = (reference['regional_' + functional] if name == 'MCMC'
                      else functionals[name + '_' + functional])
            for column, region in enumerate(regions):
                vector = values[:, column]
                order = np.argsort(vector, kind='stable')
                ordered = vector[order]
                difference = abs(np.cumsum(weights[:, order], axis=1))
                widths = np.diff(ordered)
                W = (difference[:, :-1] @ widths) / reference[
                    'regional_' + functional][:, column].std(ddof=1)
                K = (difference[:, :-1] * (widths > 0)).max(axis=1)
                for metric, metric_values in (('W1', W), ('K', K)):
                    arrays[functional + '_' + region + '_' + law + '_'
                           + metric] = metric_values
                    for method in METHODS:
                        actual = accuracy[(accuracy.method == method)
                            & (accuracy.region == region)
                            & (accuracy.functional == functional)].iloc[0]
                        observed = (actual.w1_standardized if metric == 'W1'
                                    else actual.cdf_distance)
                        rows.append(dict(dataset=DATASET, method=method,
                            region=region, functional=functional, law=law,
                            metric=metric,
                            observed_mcse=actual[metric + '_mcse'],
                            **null_summary(metric_values, observed)))

    pd.DataFrame(rows).to_csv(HERE / 'noise/regional_benchmarks.csv',
                             index=False)
    np.savez_compressed(HERE / 'noise/regional_null_replicates.npz', **arrays)


def freeze_design(stations):
    count = len(stations)
    order = np.argsort(stations.latitude.to_numpy(), kind='stable')
    country = 'UK' if DATASET == 'uk' else (
        'France' if DATASET == 'france' else 'Canada')
    regions = OrderedDict([(country, np.ones(count, dtype=bool))])
    if DATASET == 'uk':
        northing = stations.northing_km.to_numpy()
        regions['north'], regions['south'] = northing >= 700, northing < 700
        north_order = np.argsort(northing, kind='stable')
        for name, fraction in [('northern_third', 3), ('northern_tenth', 10)]:
            mask = np.zeros(count, dtype=bool)
            mask[north_order[-int(np.ceil(count / fraction)):]] = True
            regions[name] = mask

    thirds = np.array_split(order, 3)
    for name, ids in zip(['south', 'middle', 'north'], thirds):
        mask = np.zeros(count, dtype=bool)
        mask[ids] = True
        key = 'latitude_' + name if DATASET == 'uk' else name
        regions[key] = mask

    mask = np.zeros(count, dtype=bool)
    mask[order[-int(np.ceil(count / 10)):]] = True
    regions['latitude_northern_tenth' if DATASET == 'uk'
             else 'northern_tenth'] = mask
    if DATASET == 'france':
        # The northern Corsican tip lies above 43 degrees latitude.
        regions['Corsica'] = pd.to_numeric(stations.department_file).eq(20)

    shortest = stations.sort_values(['n_years', 'station_id']).iloc[0]
    if DATASET == 'france':
        other = stations.sort_values(['altitude_m', 'station_id'],
                                       ascending=[False, True]).iloc[0]
    else:
        other = stations.sort_values(['latitude', 'station_id'],
                                       ascending=[False, True]).iloc[0]

    chosen = list(dict.fromkeys([int(shortest.station_index),
                                 int(other.station_index)]))
    if len(chosen) == 1:
        chosen.append(next(i for i in range(count) if i != chosen[0]))

    np.savez_compressed(HERE / 'region_masks.npz',
        region_names=list(regions), masks=np.stack(list(regions.values())))
    write_json(HERE / 'analysis_design.json', dict(
        region_selection_uses_posterior=False,
        local_selection_uses_posterior=False,
        regions={name: int(mask.sum()) for name, mask in regions.items()},
        local_stations=stations.iloc[chosen].to_dict('records'),
        approximation_draws=DRAWS, reference_chains=CHAINS,
        reference_draws_per_chain=RETAINED, bootstrap_block_size=BLOCK,
        bootstrap_replicates=REPLICATES, seed=SEED))
    return regions, chosen


def main():
    global DATASET, CASE, HERE, MQ, TMC
    global DRAWS, CHAINS, RETAINED, BLOCK, REPLICATES, SEED

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['UK', 'France', 'Canada'])
    parser.add_argument('--draws', type=int, default=20000)
    parser.add_argument('--bootstrap-replicates', type=int, default=200)
    parser.add_argument('--block-size', type=int, default=250)
    args = parser.parse_args()
    DATASET = normalize_dataset(args.dataset)
    paths = target_paths(ROOT, DATASET)
    case = paths['case']
    CASE, HERE = paths['mcmc'], case / 'comparison'
    MQ, TMC = case / 'l_mq', case / 'l_mq_tmc'
    if (HERE / 'evaluation_complete.json').exists():
        raise FileExistsError('Preserve completed evaluation outputs first')

    required = [MQ / 'baseline_mq.npz', TMC / 'TAYLOR_THIRD.npz',
                CASE / 'completion_verification.json']
    for path in required:
        if not path.is_file():
            raise FileNotFoundError('Run the matching method: ' + str(path))

    model, _, _ = load_target(DATASET)
    fit, _, baseline = load_saved_fit(DATASET)
    verified = json.loads((CASE / 'completion_verification.json').read_text())
    CHAINS, RETAINED = verified['chains'], verified['retained_per_chain']
    DRAWS, REPLICATES, BLOCK = (args.draws, args.bootstrap_replicates,
                               args.block_size)
    if RETAINED % BLOCK or RETAINED // BLOCK < 2:
        raise ValueError('Use at least two complete MCSE blocks per chain')
    if DRAWS < 2 or REPLICATES < 2:
        raise ValueError('Use at least two draws and bootstrap replicates')

    config = json.loads((ROOT / 'package/_shared/configurations'
                         / f'{case.name}_l_mq.json').read_text())
    SEED = config['seed']
    stations = pd.read_csv(paths['stations'], dtype=str)
    key = ('src_id' if DATASET == 'uk' else 'station_id'
           if DATASET == 'france' else 'fixed_station_id')
    stations = stations.rename(columns={key: 'station_id'})
    for column in ['latitude', 'longitude', 'easting_km', 'northing_km',
                   'altitude_m', 'n_years', 'n_observations']:
        if column in stations:
            stations[column] = pd.to_numeric(stations[column])
    if 'n_years' not in stations:
        stations['n_years'] = stations.n_observations
    stations['station_index'] = np.arange(len(stations))
    HERE.mkdir(parents=True, exist_ok=True)
    stations.to_csv(HERE / 'stations.csv', index=False)

    started = time.perf_counter()
    regions, chosen = freeze_design(stations)
    means, sd, gamma, shift = analytic_moments(model, fit, baseline)
    draws, functionals, local = draw_approximations(
        model, fit, regions, chosen, means, sd, gamma, shift)
    fields, reference, reference_local = draw_reference(model, regions, chosen)
    local.update(reference_local)
    local['station_names'] = stations.iloc[chosen].station_name.to_numpy()
    np.savez_compressed(HERE / 'local_funnels.npz', **local)
    third_local = {'station_names': local['station_names']}
    third_local.update({key: value for key, value in local.items()
                         if key.startswith('TAYLOR_THIRD_')})
    np.savez_compressed(TMC / 'local_draws.npz', **third_local)
    frame = station_accuracy(stations, means, sd, draws, reference, fields[2])
    accuracy = regional_accuracy(regions, means, functionals, reference,
                                   metrics)
    field_precision(fields, reference, means)
    regional_noise(functionals, reference, accuracy, regions, metrics)

    for method, folder in [('MQ', MQ), ('TAYLOR_THIRD', TMC)]:
        part = frame[frame.method == method]
        part.to_csv(folder / f'{method}_station_accuracy.csv', index=False)
        accuracy[accuracy.method == method].to_csv(
            folder / 'regional_accuracy.csv', index=False)
    summary = dict(complete=True, dataset=DATASET,
        approximate_draws=DRAWS, reference_chains=CHAINS,
        reference_draws_per_chain=RETAINED, paired_approximation_draws=True,
        mcmc_used_for_fitting=False, quantile_method='inverted_cdf',
        regions=list(regions), evaluation_wall_s=time.perf_counter() - started,
        sampler_parameters_pass=verified['all_sampler_parameters_pass'],
        physical_fields_pass=verified['all_physical_fields_pass'])
    write_json(HERE / 'evaluation_complete.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
