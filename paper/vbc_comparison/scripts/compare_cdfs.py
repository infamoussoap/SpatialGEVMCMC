"""Compare current-mesh L-MQ, VBC and TMC posterior CDFs with MCMC.

VBC is a fixed translation of the saved paired Gaussian reconstruction.
This script does not fit corrections, reject unsupported draws, refit the
Laplace approximation, or advance the matching MCMC references.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.distribution_metrics import distribution_comparison


COUNTRIES = ['UK', 'France', 'Canada']
METHODS = ['MCMC', 'MQ', 'VBC', 'TAYLOR_THIRD']
LABELS = dict(MCMC='MCMC', MQ='L-MQ', VBC='L-MQ-VBC (joint)',
              TAYLOR_THIRD='L-MQ-TMC')
COLORS = dict(MCMC='black', MQ='C0', VBC='C2', TAYLOR_THIRD='C1')
STYLES = dict(MCMC='-', MQ='--', VBC='-.', TAYLOR_THIRD='-')
plt.rcParams['text.usetex'] = True
plt.rcParams.update({'font.family': 'serif', 'font.size': 12,
                     'axes.titlesize': 13, 'legend.fontsize': 10,
                     'pdf.fonttype': 42})


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, record):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()

        raise TypeError(type(value).__name__)

    path.write_text(json.dumps(record, indent=2, default=convert,
                               allow_nan=False) + '\n')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)

    return digest.hexdigest()


def load_npz(path, exclude=()):
    with np.load(path) as saved:
        return {key: saved[key] for key in saved.files if key not in exclude}


def coefficient(xi):
    xi = np.asarray(xi)
    g = -np.log(-np.log1p(-.01))
    return np.divide(np.expm1(g * xi), xi, out=np.full_like(xi, g),
                     where=xi != 0)


def tex_escape(value):
    escapes = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
               '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
               '^': r'\textasciicircum{}', '\\': r'\textbackslash{}'}
    return ''.join(escapes.get(char, char) for char in str(value))


def fit_status(report):
    converged = report.get('converged', report.get('optimizer_converged'))
    reliable = report.get('numerical_reliable')
    continuation = report.get('continuation_stable')
    optimization = ('not reported' if converged is None else
                    'converged' if converged else 'not converged')
    numerical = ('not reported' if reliable is None else
                 'passed' if reliable else 'failed')
    sensitivity = ('not reported' if continuation is None else
                   'stable' if continuation else 'sensitive')
    return dict(converged=converged, numerical_reliable=reliable,
                continuation_stable=continuation,
                optimization_status=optimization,
                numerical_status=numerical,
                continuation_status=sensitivity)


def station_extremes(country, count):
    with np.load(ROOT / 'mesh' / country / 'data.npz') as saved:
        values = saved['values']
        indices = saved['station_index']

    lower, upper = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(lower, indices, values)
    np.maximum.at(upper, indices, values)
    if not np.isfinite(np.r_[lower, upper]).all():
        raise ValueError('Every station must have observed block values')

    return lower, upper


def verify_observation_identity(country, stations):
    fields = dict(UK=('src_id', 'annual_max_rainfall_mm'),
                  France=('station_id', 'annual_max_temperature_c'),
                  Canada=('fixed_station_id', 'max_monthly_snowfall_cm'))
    key, value = fields[country]
    geometry = ROOT / 'mesh' / country
    annual = ROOT / 'data/clean_data' / country / 'annual_maxima.csv'
    manifest_path = ROOT / 'data/input_manifest.json'
    manifest = read_json(manifest_path)[country]
    paths = [annual, geometry / 'mesh.npz', geometry / 'stations.csv']
    hashes = ['source_csv_sha256', 'mesh_sha256', 'stations_sha256']
    for path, hash_key in zip(paths, hashes):
        if sha256(path) != manifest[hash_key]:
            raise ValueError('Frozen canonical input changed: ' + str(path))

    cached = load_npz(geometry / 'data.npz')
    ids = stations.station_id.to_numpy(dtype=str)
    np.testing.assert_array_equal(cached['station_ids'].astype(str), ids)
    frozen = pd.read_csv(geometry / 'stations.csv', dtype={key: str})
    np.testing.assert_array_equal(frozen[key].to_numpy(dtype=str), ids)
    table = pd.read_csv(annual, dtype={key: str})
    table = table[table[key].isin(ids)].sort_values([key, 'year'])
    if table.duplicated([key, 'year']).any():
        raise ValueError('Canonical annual data have duplicate station years')

    index = table[key].map({sid: i for i, sid in enumerate(ids)})
    np.testing.assert_array_equal(cached['station_index'],
                                   index.to_numpy(dtype=np.int64))
    np.testing.assert_array_equal(cached['values'], table[value].to_numpy())
    np.testing.assert_allclose(cached['station_xy'],
        stations[['easting_km', 'northing_km']].to_numpy(), rtol=0, atol=1e-9)
    if len(ids) != manifest['stations'] or len(table) != manifest[
            'observed_maxima']:
        raise ValueError('Canonical data dimensions do not match manifest')

    audit = dict(cached_station_ids_match=True,
                  cached_station_order_matches=True,
                  cached_observation_values_match=True,
                  cached_observation_indices_match=True,
                  frozen_input_hashes_verified=True,
                  stations=len(ids), observed_maxima=len(table))
    return audit, paths + [geometry / 'data.npz', manifest_path]


def shifted_functionals(country, source, shift, masks, chunk_size):
    shared = source / 'l_mq/shared_mq'
    mu = np.load(shared / 'mu.npy', mmap_mode='r')
    scale = np.load(shared / 'scale.npy', mmap_mode='r')
    xi = np.load(shared / 'xi.npy', mmap_mode='r')
    if mu.shape != scale.shape or shift.shape != (mu.shape[1], 2):
        raise ValueError('VBC shifts must match saved station draw order')
    if xi.shape != (len(mu),) or masks.shape[1] != mu.shape[1]:
        raise ValueError('Saved Gaussian draws and region masks disagree')

    lower, upper = station_extremes(country, mu.shape[1])
    average = np.empty((len(mu), len(masks)))
    maximum = np.empty_like(average)
    tmc = load_npz(source / 'l_mq_tmc/TAYLOR_THIRD.npz')['station_shift']
    shifts = dict(MQ=np.zeros_like(shift), VBC=shift, TAYLOR_THIRD=tmc)
    violations = {method: np.zeros(mu.shape[1], dtype=np.int64)
                  for method in shifts}
    invalid_draws = {method: 0 for method in shifts}
    invalid_north = {method: 0 for method in shifts}
    eta_multiplier = np.exp(shift[:, 1])
    names = load_npz(source / 'comparison/region_masks.npz')['region_names']
    north = masks[list(names).index('north')]

    for first in range(0, len(mu), chunk_size):
        last = min(first + chunk_size, len(mu))
        location = mu[first:last] + shift[:, 0]
        contribution = scale[first:last] * eta_multiplier
        returns = location + contribution
        if not np.isfinite(returns).all():
            raise ValueError('VBC translated return levels are nonfinite')

        for column, mask in enumerate(masks):
            part = returns[:, mask]
            average[first:last, column] = part.mean(axis=1)
            maximum[first:last, column] = part.max(axis=1)

        shape = xi[first:last, None]
        sigma = scale[first:last] / coefficient(xi[first:last])[:, None]
        extreme = np.where(shape >= 0, lower, upper)
        for method, delta in shifts.items():
            location = mu[first:last] + delta[:, 0]
            shifted_sigma = sigma * np.exp(delta[:, 1])
            bad = 1 + shape * (extreme - location) / shifted_sigma <= 0
            violations[method] += bad.sum(axis=0)
            invalid_draws[method] += int(bad.any(axis=1).sum())
            invalid_north[method] += int(bad[:, north].any(axis=1).sum())

    support = dict(draws=len(mu), stations=mu.shape[1],
                   unsupported_draws_retained=True, methods={})
    for method in shifts:
        support['methods'][method] = dict(
            method_label=LABELS[method],
            invalid_joint_draws=invalid_draws[method],
            invalid_station_draw_pairs=int(violations[method].sum()),
            invalid_north_draws=invalid_north[method],
            maximum_station_violation_rate=float(
                violations[method].max() / len(mu)))

    return average, maximum, support, violations


def local_distributions(country, source, shift, stations):
    comparison = source / 'comparison'
    local = load_npz(comparison / 'local_funnels.npz', ['station_names'])
    design = read_json(comparison / 'analysis_design.json')
    local['station_names'] = np.array([item['station_name'] for item in
                                      design['local_stations']], dtype=str)
    chosen = [item['station_index'] for item in design['local_stations']]
    ids = [str(item['station_id']) for item in design['local_stations']]
    if stations.iloc[chosen].station_id.tolist() != ids:
        raise ValueError('Predefined station indices and IDs disagree')

    shared = source / 'l_mq/shared_mq'
    mu = np.load(shared / 'mu.npy', mmap_mode='r')[:, chosen]
    scale = np.load(shared / 'scale.npy', mmap_mode='r')[:, chosen]
    tmc = load_npz(source / 'l_mq_tmc/TAYLOR_THIRD.npz')['station_shift']
    local['MQ_return'] = mu + scale
    local['VBC_mu'] = local['MQ_mu'] + shift[chosen, 0]
    local['VBC_eta'] = local['MQ_eta'] + shift[chosen, 1]
    local['VBC_return'] = (mu + shift[chosen, 0]
                           + scale * np.exp(shift[chosen, 1]))
    local['TAYLOR_THIRD_return'] = (mu + tmc[chosen, 0]
                                    + scale * np.exp(tmc[chosen, 1]))
    xi = np.load(source / 'mcmc/posterior/xi_samples.npy',
                  mmap_mode='r').reshape(-1)
    if len(xi) != len(local['MCMC_mu']):
        raise ValueError('MCMC shape draws and local saved fields disagree')

    local['MCMC_return'] = (local['MCMC_mu'] + coefficient(xi)[:, None]
                            * np.exp(local['MCMC_eta']))
    return local, design['local_stations']


def analytic_means(source, masks, shift):
    saved = load_npz(source / 'l_mq/shared_mq/mq_normalizers.npz')
    tmc = load_npz(source / 'l_mq_tmc/TAYLOR_THIRD.npz')['station_shift']
    mu, gamma = saved['base_mu'], saved['gamma']
    station = dict(MQ=mu + gamma,
                   VBC=mu + shift[:, 0] + gamma * np.exp(shift[:, 1]),
                   TAYLOR_THIRD=mu + tmc[:, 0]
                   + gamma * np.exp(tmc[:, 1]))
    regional = {method: np.array([values[mask].mean() for mask in masks])
                for method, values in station.items()}
    return station, regional


def metric_rows(country, draws, reference, means, status):
    rows = []
    names = list(draws['region_names'])
    for column, region in enumerate(names):
        for functional in ['average', 'maximum']:
            target = reference['regional_' + functional][:, column]
            for method in METHODS:
                sample = (target if method == 'MCMC' else
                          draws[method + '_' + functional][:, column])
                exact = (means[method][column] if functional == 'average'
                         and method != 'MCMC' else None)
                row = distribution_comparison(sample, target,
                                                exact_mean=exact)
                lower = float((target < row['lower_95']).mean())
                upper = float((target > row['upper_95']).mean())
                row.update(dataset=country, method=method,
                           method_label=LABELS[method], region=str(region),
                           functional=functional, D=row[
                               'standardized_mean_error'],
                           S=row['sd_ratio'], K=row['cdf_distance'],
                           W=row['w1_standardized'], L=lower, U=upper,
                           lower_tail_content=lower,
                           upper_tail_content=upper,
                           vbc_converged=status['converged'],
                           vbc_numerical_reliable=status[
                               'numerical_reliable'],
                           vbc_optimization_status=status[
                               'optimization_status'],
                           vbc_numerical_status=status['numerical_status'],
                           vbc_continuation_stable=status[
                               'continuation_stable'],
                           vbc_continuation_status=status[
                               'continuation_status'],
                           mean_estimator='analytic Gaussian exponential '
                               'tilt' if exact is not None else 'empirical')
                rows.append(row)

    return pd.DataFrame(rows)


def check_saved_metrics(source, frame):
    original = pd.read_csv(source / 'comparison/regional_accuracy.csv')
    columns = ['standardized_mean_error', 'sd_ratio', 'cdf_distance',
               'w1_standardized', 'lower_tail_content', 'upper_tail_content']
    maximum = 0.
    for row in original.itertuples():
        chosen = frame[(frame.method == row.method)
                       & (frame.region == row.region)
                       & (frame.functional == row.functional)]
        if len(chosen) != 1:
            raise ValueError('Saved regional comparison identity mismatch')

        for column in columns:
            difference = abs(float(chosen.iloc[0][column])
                             - float(getattr(row, column)))
            maximum = max(maximum, difference)

    if maximum > 1e-10:
        raise ValueError('Recomputed MQ/TMC metrics differ: '
                         + str(maximum))

    return maximum


def analyze_case(country, output, chunk_size):
    source = ROOT / 'results' / country
    folder = output / country
    report = read_json(folder / 'report.json')
    fitted = load_npz(folder / 'fit.npz')
    status = fit_status(report)
    stations = pd.read_csv(source / 'comparison/stations.csv',
                           dtype={'station_id': str})
    shift = np.asarray(fitted['station_shift'], dtype=float)
    if shift.shape != (len(stations), 2) or not np.isfinite(shift).all():
        raise ValueError('fit.npz requires a finite (N,2) station_shift')

    baseline = read_json(source / 'l_mq/baseline_report.json')
    fingerprint = baseline['model_fingerprint']
    if 'model_fingerprint' not in report:
        raise ValueError('VBC report must provide model_fingerprint')
    if report['model_fingerprint'] != fingerprint:
        raise ValueError('VBC and saved L-MQ model fingerprints disagree')

    observation_audit, observation_paths = verify_observation_identity(
        country, stations)

    draws = load_npz(source / 'comparison/posterior_functionals.npz')
    reference = load_npz(source / 'comparison/reference_functionals.npz')
    regions = load_npz(source / 'comparison/region_masks.npz')
    names = draws['region_names']
    if not all(np.array_equal(names, item['region_names'])
               for item in [reference, regions]):
        raise ValueError('Saved region names or order disagree')

    masks = regions['masks'].astype(bool)
    average, maximum, support, violations = shifted_functionals(
        country, source, shift, masks, chunk_size)
    draws.update(VBC_average=average, VBC_maximum=maximum)
    station_means, means = analytic_means(source, masks, shift)
    frame = metric_rows(country, draws, reference, means, status)
    maximum_difference = check_saved_metrics(source, frame)
    local, selected = local_distributions(country, source, shift, stations)

    np.savez_compressed(folder / 'posterior_functionals.npz', **draws)
    np.savez_compressed(folder / 'local_cdfs.npz', **local)
    np.savez_compressed(folder / 'vbc_station_summaries.npz',
                        station_return_mean=station_means['VBC'],
                        unsupported_draw_counts=violations['VBC'],
                        station_ids=stations.station_id.to_numpy(dtype=str))
    frame.to_csv(folder / 'regional_metrics.csv', index=False)
    write_json(folder / 'support_diagnostics.json', support)
    small_sources = [folder / 'fit.npz', folder / 'report.json',
                     source / 'l_mq/baseline_mq.npz',
                     source / 'l_mq/baseline_report.json',
                     source / 'l_mq_tmc/TAYLOR_THIRD.npz',
                     source / 'comparison/posterior_functionals.npz',
                     source / 'comparison/reference_functionals.npz',
                     source / 'comparison/region_masks.npz',
                     source / 'comparison/stations.csv',
                     source / 'l_mq/shared_mq/mq_normalizers.npz',
                     source / 'l_mq/shared_mq/configuration.json']
    small_sources += observation_paths
    configuration = dict(
        dataset=country, model_fingerprint=fingerprint, vbc_status=status,
        observation_identity=observation_audit,
        approximation_draws=len(average),
        reference_chains=int(reference['chains']),
        reference_draws_per_chain=int(reference['draws']),
        gaussian_covariance_and_hyperparameter_law_unchanged=True,
        approximation_draws_paired=True,
        approximation_support_untruncated=True,
        mcmc_used_for_vbc_fitting=False,
        saved_mq_tmc_metrics_maximum_difference=maximum_difference,
        quantile_method='inverted_cdf',
        regional_metrics_are_descriptive_not_hypothesis_tests=True,
        plotting_grid_points=1600, plotting_cdf_quantiles=[.001, .999],
        source_sha256={str(path.relative_to(ROOT)): sha256(path)
                       for path in small_sources})
    write_json(folder / 'comparison_configuration.json', configuration)
    print(country, status, 'saved metrics error:', maximum_difference,
          'VBC support violations:',
          support['methods']['VBC']['invalid_joint_draws'],
          flush=True)
    return dict(country=country, source=source, folder=folder,
                draws=draws, reference=reference, metrics=frame,
                local=local, selected=selected, status=status)


def cdf_on_grid(sample, grid):
    return np.searchsorted(np.sort(sample), grid, side='right') / len(sample)


def grid_for_samples(samples):
    intervals = np.array([np.quantile(values, [.001, .999])
                          for values in samples])
    lower, upper = intervals[:, 0].min(), intervals[:, 1].max()
    width = max(upper - lower, .1)
    return np.linspace(lower - .04 * width, upper + .04 * width, 1600)


def status_text(cases):
    entries = []
    for case in cases:
        status = case['status']
        text = case['country'] + ': ' + status['optimization_status']
        if status['numerical_reliable'] is False:
            text += ', quadrature check failed'
        elif status['numerical_reliable'] is None:
            text += ', quadrature check not reported'
        else:
            text += ', quadrature stable'

        if status['continuation_stable'] is False:
            text += ', continuation-sensitive'
        elif status['continuation_stable'] is None:
            text += ', continuation check not reported'
        else:
            text += ', continuation stable'

        entries.append(text)

    return tex_escape('VBC status\n' + '\n'.join(entries))


def save_figure(figure, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ['pdf', 'png']:
        figure.savefig(folder / f'{name}.{extension}', dpi=200,
                       bbox_inches='tight')

    plt.close(figure)


def plot_regions(cases, output, north=True, differences=False):
    fig, axes = plt.subplots(2, len(cases), squeeze=False,
                              figsize=(3.6 * len(cases), 5.8),
                              sharey='row', layout='constrained')
    label = 'North' if north else 'Whole network'
    for column, case in enumerate(cases):
        names = list(case['draws']['region_names'])
        region = 'north' if north else case['country']
        index = names.index(region)
        for row, functional in enumerate(['average', 'maximum']):
            axis = axes[row, column]
            reference = case['reference']['regional_' + functional][
                :, index]
            center, sd = reference.mean(), reference.std(ddof=1)
            samples = {'MCMC': (reference - center) / sd}
            samples.update({method: (case['draws'][method + '_'
                + functional][:, index] - center) / sd for method in
                ['MQ', 'VBC', 'TAYLOR_THIRD']})
            grid = (np.linspace(-5, 5, 1600) if differences else
                    grid_for_samples(samples.values()))
            reference_cdf = cdf_on_grid(samples['MCMC'], grid)

            for method in METHODS:
                if differences and method == 'MCMC':
                    continue

                cdf = cdf_on_grid(samples[method], grid)
                if differences:
                    cdf = cdf - reference_cdf

                axis.plot(grid, cdf, color=COLORS[method],
                           linestyle=STYLES[method], linewidth=1.3,
                           label=LABELS[method])

            if differences:
                axis.axhline(0, color='.45', linewidth=.7)
            else:
                axis.set_ylim(0, 1)

            axis.grid(alpha=.12)
            if row == 0:
                axis.set_title(case['country'])
            if row == 1:
                axis.set_xlabel('MCMC SD units')
            if column == 0:
                ylabel = label + ' ' + functional
                ylabel += '\nCDF difference' if differences else ' CDF'
                axis.set_ylabel(ylabel)

    location = 'upper right' if differences else 'lower right'
    axes[0, 0].legend(frameon=False, loc=location)
    fig.text(.5, -.025, status_text(cases), ha='center', va='top', fontsize=8)
    name = 'north' if north else 'network'
    name += '_cdf_differences' if differences else '_cdfs'
    save_figure(fig, output / 'figures', name)


def plot_local(case, output):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.9), sharey=True,
                              layout='constrained')
    fields = [('mu', r'$\mu$'), ('eta', r'$\eta=\log\sigma$'),
              ('return', r'$z_{100}$')]
    for row, station in enumerate(case['selected']):
        for column, (field, label) in enumerate(fields):
            axis = axes[row, column]
            reference = case['local']['MCMC_' + field][:, row]
            center, sd = reference.mean(), reference.std(ddof=1)
            samples = {method: (case['local'][method + '_' + field][:, row]
                                - center) / sd for method in METHODS}
            grid = grid_for_samples(samples.values())
            for method in METHODS:
                axis.plot(grid, cdf_on_grid(samples[method], grid),
                           color=COLORS[method], linestyle=STYLES[method],
                           linewidth=1.3, label=LABELS[method])

            axis.set_ylim(0, 1)
            axis.grid(alpha=.12)
            if row == 0:
                axis.set_title(label)
            if row == 1:
                axis.set_xlabel(label + ' (MCMC SD units)')
            if column == 0:
                title = station['station_name'].replace('-', ' ').title()
                axis.set_ylabel(tex_escape(title) + '\nCDF')

    axes[0, 0].legend(frameon=False, loc='lower right')
    fig.suptitle(case['country'] + ': predefined station posteriors')
    fig.text(.5, -.025, status_text([case]), ha='center', va='top', fontsize=8)
    save_figure(fig, output / 'figures',
                'station_cdfs_' + case['country'].lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=COUNTRIES,
                         default=COUNTRIES)
    parser.add_argument('--output', type=Path,
                         default=ROOT / 'vbc_comparison')
    parser.add_argument('--chunk-size', type=int, default=256)
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--no-station-plots', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT) or args.chunk_size < 1:
        raise ValueError('Use a project output folder and positive chunks')

    cases = [analyze_case(country, output, args.chunk_size)
             for country in args.datasets]
    frame = pd.concat([case['metrics'] for case in cases], ignore_index=True)
    frame.to_csv(output / 'regional_metrics.csv', index=False)
    frame[frame.region.eq('north')].to_csv(output / 'north_metrics.csv',
                                          index=False)
    if not args.no_plots:
        for north in [True, False]:
            for differences in [False, True]:
                plot_regions(cases, output, north, differences)

        if not args.no_station_plots:
            for case in cases:
                plot_local(case, output)

    write_json(output / 'comparison_summary.json', dict(
        datasets=args.datasets, methods=LABELS,
        vbc_status={case['country']: case['status'] for case in cases},
        regional_metrics=str((output / 'regional_metrics.csv').relative_to(
            ROOT)), paired_gaussian_draws=True,
        original_gev_support_violations_retained=True,
        no_mcmc_used_for_correction_fitting=True,
        plots_generated=not args.no_plots,
        script_sha256=sha256(Path(__file__))))
    print('Comparison complete:', output, flush=True)


if __name__ == '__main__':
    main()
