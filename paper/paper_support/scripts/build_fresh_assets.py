"""Rebuild manuscript evidence from the current completed experiments."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'paper_support/fresh_run_assets'
COUNTRIES = ['UK', 'France', 'Canada']
METHODS = [('MQ', 'L-MQ', 'C0'), ('TAYLOR_THIRD', 'L-MQ-TMC', 'C1')]
REFERENCE_FAILURES = []
plt.rcParams['text.usetex'] = True
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13,
                     'font.family': 'serif', 'legend.fontsize': 11,
                     'pdf.fonttype': 42})


def read_json(path):
    return json.loads(path.read_text())


def tex_escape(value):
    return str(value).replace('_', r'\_').replace('&', r'\&')


def write_table(name, caption, label, columns, rows, alignment):
    lines = [r'\begin{table}[htbp]', r'\centering\small',
             '\\caption{' + caption + '}', '\\label{' + label + '}',
             '\\begin{tabular}{' + alignment + '}', r'\toprule',
             ' & '.join(columns) + r'\\', r'\midrule']
    lines += [' & '.join(map(str, row)) + r'\\' for row in rows]
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    (OUTPUT / 'tables' / (name + '.tex')).write_text('\n'.join(lines))


def save_figure(figure, name):
    if REFERENCE_FAILURES and name != 'meshes':
        warning = 'MCMC convergence screens failed: '
        figure.text(.5, 1.02, warning + ', '.join(REFERENCE_FAILURES),
                    ha='center', fontsize=10, color='#a01818')
    for extension in ['pdf', 'png']:
        figure.savefig(OUTPUT / 'figures' / f'{name}.{extension}', dpi=180,
                       bbox_inches='tight')

    plt.close(figure)


def check_reference_completion(summary):
    if not summary.get('complete'):
        raise ValueError('The MCMC reference has not completed')
    if summary['diagnostic_screen_passed']:
        return True
    if (summary['stopping_reason'] != 'sampling_cap_reached'
            or summary['samples_per_chain'] != summary['maximum_samples']):
        raise ValueError('Failed MCMC reference stopped before its cap')
    return False


def load_case(country):
    case = ROOT / 'results' / country
    comparison = case / 'comparison'
    assert read_json(comparison / 'evaluation_complete.json')
    summary = read_json(case / 'mcmc/summary.json')
    check_reference_completion(summary)
    manifest = read_json(case / 'mcmc/posterior/draw_manifest.json')
    metadata = read_json(case / 'mcmc/posterior/metadata.json')
    baseline = read_json(case / 'l_mq/baseline_report.json')
    assert baseline['model_fingerprint'] == metadata['model_fingerprint']
    assert baseline['final_regularization'] == 0
    assert baseline['marginal_optimizer_success']

    stations = pd.read_csv(comparison / 'stations.csv',
                           dtype={'station_id': str})
    frames = {method: pd.read_csv(comparison /
              (method + '_station_accuracy.csv'),
              dtype={'station_id': str}) for method, _, _ in METHODS}
    regions = pd.read_csv(comparison / 'regional_accuracy.csv')
    with np.load(comparison / 'posterior_functionals.npz') as saved:
        functions = dict(saved)

    with np.load(comparison / 'reference_functionals.npz') as saved:
        reference = dict(saved)

    with np.load(case / 'l_mq_tmc/TAYLOR_THIRD.npz') as saved:
        correction = dict(saved)

    with np.load(case / 'l_mq/baseline_mq.npz') as saved:
        gaussian = dict(saved)

    design = read_json(comparison / 'analysis_design.json')
    assert int(reference['chains']) == 5
    assert int(reference['draws']) == summary['samples_per_chain']
    assert len(stations) == len(frames['MQ']) == len(frames['TAYLOR_THIRD'])
    assert np.array_equal(frames['MQ'].station_id,
                          frames['TAYLOR_THIRD'].station_id)
    for method, _, _ in METHODS:
        frame = frames[method]
        assert np.isfinite(frame.select_dtypes('number')).all().all()
        for field, index in [('mu', 0), ('eta', 1), ('return', 2)]:
            computed = ((frame[field + '_mean'] - reference['means'][index])
                        / np.sqrt(reference['variances'][index]))
            np.testing.assert_allclose(computed,
                frame[field + '_standardized_error'], atol=2e-12)

        for row in regions.query('method == @method').itertuples():
            column = list(functions['region_names']).index(row.region)
            approximate = functions[method + '_' + row.functional][:, column]
            target = reference['regional_' + row.functional][:, column]
            distance = ks_2samp(approximate, target).statistic
            assert abs(distance - row.cdf_distance) < 1e-12

    gamma = np.load(case / 'l_mq/shared_mq/mq_normalizers.npz')['gamma']
    shift = correction['station_shift']
    change = (frames['TAYLOR_THIRD'].return_mean
              - frames['MQ'].return_mean)
    predicted = shift[:, 0] + gamma * np.expm1(shift[:, 1])
    np.testing.assert_allclose(change, predicted, atol=1e-10)

    return dict(country=country, case=case, comparison=comparison,
                summary=summary, manifest=manifest, metadata=metadata,
                baseline=baseline, stations=stations, frames=frames,
                regions=regions, functions=functions, reference=reference,
                design=design, correction=correction, gaussian=gaussian,
                gamma=gamma)


def cohort_cost_tables(cases):
    cohorts, costs, precision, checks, tuning = [], [], [], [], []
    failed = [case['country'] for case in cases
              if not case['summary']['diagnostic_screen_passed']]
    reference_note = ('MCMC convergence screens pass for all references.'
        if not failed else 'MCMC convergence screens fail at their caps for '
        + ', '.join(failed) + '; reference accuracy remains unresolved.')
    for case in cases:
        country = case['country']
        stations, summary = case['stations'], case['summary']
        count = len(pd.read_csv(ROOT / 'data/clean_data' / country /
                               'annual_maxima.csv'))
        with np.load(ROOT / 'mesh' / country / 'mesh.npz') as saved:
            m, triangles = len(saved['vertices']), len(saved['triangles'])

        years = stations.n_years
        cohorts.append([country, f'{len(stations):,}', f'{count:,}',
                        f'{years.min():.0f}--{years.max():.0f}',
                        f'{years.median():.0f}', f'{m:,}', f'{2*m+5:,}'])
        convergence = summary['convergence']['all_sampler_parameters']
        tmc = read_json(case['case'] / 'l_mq_tmc/TAYLOR_THIRD_report.json')
        costs.append([country, f"{summary['samples_per_chain']:,}",
                      f"{summary['timing']['sampler_total_s']/60:.2f}",
                      f"{convergence['max_rhat']:.4f}",
                      f"{convergence['min_bulk_ess']:.0f}",
                      f"{convergence['min_tail_ess']:.0f}",
                      f"{case['baseline']['fit_s']:.2f}",
                      f"{tmc['fit_s']:.3f}"])
        field_precision = pd.read_csv(case['comparison'] /
                                      'field_mean_precision.csv')
        for row in field_precision.query('method == "MQ"').itertuples():
            precision.append([country, '$\\mu$' if row.field == 'mu'
                              else '$\\eta$',
                              f'{row.reference_mcse_median:.5f}',
                              f'{row.reference_mcse_q95:.5f}',
                              f'{row.reference_mcse_max:.5f}'])

        baseline = case['baseline']
        factor_error = baseline['conditional']['factor_relative_error']
        checks.append([country,
                       f"{baseline['marginal_gradient_norm']:.2e}",
                       f"{baseline['curvature_relative_step_difference']:.2e}",
                       f'{factor_error:.2e}',
                       f"{tmc['minimum_mode_support']:.3f}"])
        frozen = np.asarray(case['metadata']['frozen_angles'])
        assert np.array_equal(
            frozen, np.broadcast_to(frozen[0], frozen.shape))
        angles = np.rad2deg(frozen[0])
        tuning.append([country, f'{angles[0]:.3f}', f'{angles[1]:.3f}'])

    write_table('cohorts', '1996--2025 cohorts after source quality '
        'control, at least 70\\% annual valid-day coverage, and at least '
        'ten accepted years. Blocks are observed station--year pairs; '
        '$m$ is the number of mesh vertices per field.', 'tab:data',
        ['Dataset', 'Stations', 'Blocks', 'Years', 'Median', '$m$', '$2m+5$'],
        cohorts, 'lrrrrrr')
    write_table('cost', 'Five-chain MCMC totals and approximation fitting '
        'components. Draws are retained per chain; '
        'MCMC minutes sum complete sampler-call timers including warmup '
        'and all continuations. Diagnostic extrema cover sampler '
        'coordinates and natural-scale checks. '
        'L-MQ and incremental TMC seconds exclude shared draw generation '
        'and posterior assessment. ' + reference_note, 'tab:cost',
        ['Dataset', 'Draws', 'MCMC min', '$\\max\\rh$',
         'Min bulk', 'Min tail', 'MQ s', 'TMC s'], costs, 'lrrrrrrr')
    write_table('precision', 'Reference field-mean MCSEs in matching '
        'station posterior SD units, using the larger of within-chain '
        'batch and between-chain mean standard errors.', 'tab:precision',
        ['Dataset', 'Field', 'Median', '95th percentile', 'Maximum'],
        precision, 'llrrr')
    write_table('fit_checks', 'Numerical fit checks. Gradient is '
        'the marginal objective gradient norm; curvature compares two '
        'finite-difference step sizes. Factor error is the conditional '
        'precision factorization residual. Support is the minimum '
        '$1+\\xi(y-\\mu)e^{-\\eta}$ at the conditional mode. Final '
        'regularization is zero for all fits.', 'tab:fit-checks',
        ['Dataset', 'Gradient', 'Curvature', 'Factor error', 'Support'],
        checks, 'lrrrr')
    write_table('angles', 'Frozen trajectory angles in degrees for the '
        'five-chain runs. Angles are shared across chains and '
        'preserved in every retained continuation.', 'tab:frozen-angles',
        ['Dataset', 'Field/shape', 'Centered hyperparameters'], tuning,
        'lrr')


def comparison_tables(cases):
    stations, north, paired, all_regions, shifts, attribution = ([] for _
                                                              in range(6))
    for case in cases:
        country = case['country']
        for method, label, _ in METHODS:
            frame = case['frames'][method]
            values = [frame[x + '_standardized_error'].abs().mean()
                      for x in ['mu', 'eta', 'return', 'q025', 'q975']]
            stations.append([country, label] + [f'{v:.3f}' for v in values]
                + [str((frame.lower_tail_content > .05).sum()),
                   str((frame.upper_tail_content > .05).sum()),
                   str((frame.location_sd_ratio < .9).sum())])

        for row in case['regions'].itertuples():
            label = 'L-MQ' if row.method == 'MQ' else 'L-MQ-TMC'
            values = [f'{row.standardized_mean_error:+.3f}',
                      f'{row.sd_ratio:.3f}', f'{row.cdf_distance:.3f}',
                      f'{row.lower_tail_content:.3f}',
                      f'{row.upper_tail_content:.3f}']
            if row.region == 'north':
                north.append([country, row.functional, label] + values)
                if row.method == 'TAYLOR_THIRD':
                    paired.append([country, row.functional,
                        f'$[{row.K_ci_lower:.3f},{row.K_ci_upper:.3f}]$',
                        f'${row.delta_vs_mq_K:+.3f}$',
                        f'$[{row.delta_vs_mq_K_ci_lower:+.3f},'
                        f'{row.delta_vs_mq_K_ci_upper:+.3f}]$'])

            all_regions.append(row._asdict() | {'dataset': country})

        shift = case['correction']['station_shift']
        cov = case['gaussian']['conditional_covariance']
        for i, field in enumerate(['$\\mu$', '$\\eta$']):
            standardized = np.abs(shift[:, i]) / np.sqrt(cov[:, i, i])
            shifts.append([country, field,
                           f'{np.median(standardized):.3f}',
                           f'{np.quantile(standardized, .95):.3f}',
                           f'{standardized.max():.3f}'])

        location = shift[:, 0].mean()
        scale = (case['gamma'] * np.expm1(shift[:, 1])).mean()
        frames = case['frames']
        change = (frames['TAYLOR_THIRD'].return_mean
                  - frames['MQ'].return_mean).mean()
        assert abs(change - location - scale) < 1e-10
        attribution.append([country, f'{location:+.4f}', f'{scale:+.4f}',
                            f'{location+scale:+.4f}'])

    write_table('station_accuracy', 'Network mean absolute standardized '
        'errors in station field means, return-level means, and 95\\% '
        'return-level endpoints. $L,U$ count stations whose corresponding '
        'reference tail content exceeds 0.05. $S_\\mu<0.9$ counts '
        'underdispersed location marginals.', 'tab:station-accuracy',
        ['Dataset', 'Method', '$\\mu$', '$\\eta$', '$z_{100}$',
         '$q_{.025}$', '$q_{.975}$', '$L$', '$U$', '$S_\\mu<.9$'],
        stations, 'llrrrrrrrr')
    write_table('north', 'Northern station-set functionals. $D$ is '
        'standardized mean error, $S$ the SD ratio, $K$ maximum CDF '
        'discrepancy, and $L,U$ the reference mass beyond approximate '
        '95\\% interval endpoints. North contains 296 UK, 850 French, '
        'and 273 Canadian stations.', 'tab:station-set-accuracy',
        ['Dataset', 'Functional', 'Method', '$D$', '$S$', '$K$', '$L$', '$U$'],
        north, 'lllrrrrr')
    write_table('paired', 'Circular-block bootstrap intervals (200 '
        'replicates, 250 draws per within-chain block). Negative '
        '$\\Delta K=K_{\\mathrm{TMC}}-K_{\\mathrm{MQ}}$ favors the '
        'correction. Intervals describe Monte Carlo variability '
        'conditional on the saved references.', 'tab:paired-regions',
        ['Dataset', 'Functional', 'TMC $K$ interval', '$\\Delta K$',
         '$\\Delta K$ interval'], paired, 'lllrr')
    write_table('shifts', 'Absolute station mean shifts divided by the '
        'conditional Gaussian station SD at modal hyperparameters. These '
        'coordinatewise sizes do not establish accuracy of the expansion.',
        'tab:shift-size', ['Dataset', 'Field', 'Median', '95th', 'Maximum'],
        shifts, 'llrrr')
    write_table('attribution', 'Exact change in the approximate station '
        'return-level mean, averaged over the full network, from '
        '\\eqref{eq:mean-change}. Values use response units (mm, degrees '
        'Celsius, cm); they are not area weights or '
        'posterior-SD-standardized regional errors.', 'tab:attribution',
        ['Dataset', 'Location', 'Scale', 'Total'], attribution, 'lrrr')
    pd.DataFrame(all_regions).to_csv(OUTPUT / 'all_regional_accuracy.csv',
                                     index=False)


def mean_and_regional_figures(cases):
    fig, axes = plt.subplots(3, 3, figsize=(10.3, 7.2),
                              layout='constrained')
    for column, case in enumerate(cases):
        for row, field in enumerate(['mu', 'eta', 'return']):
            axis = axes[row, column]
            for method, label, color in METHODS:
                values = case['frames'][method][field+'_standardized_error']
                axis.hist(values, bins=40, density=True, histtype='step',
                           color=color, label=label, linewidth=1.3)

            axis.axvline(0, color='.3', linewidth=.5)
            axis.set_xlabel({'mu': r'$D(\mu)$', 'eta': r'$D(\eta)$',
                             'return': r'$D(z_{100})$'}[field])
            if row == 0:
                axis.set_title(case['country'])
            if column == 0:
                axis.set_ylabel('Station density')

    axes[0, 0].legend(frameon=False)
    save_figure(fig, 'mean_errors')

    fig, axes = plt.subplots(2, 3, figsize=(10.3, 5.5),
                              layout='constrained')
    for column, case in enumerate(cases):
        j = list(case['functions']['region_names']).index('north')
        for row, functional in enumerate(['average', 'maximum']):
            axis = axes[row, column]
            target = case['reference']['regional_' + functional][:, j]
            center, sd = target.mean(), target.std(ddof=1)
            samples = [('MCMC', target, 'black')]
            samples += [(label, case['functions'][method + '_' + functional]
                         [:, j], color) for method, label, color in METHODS]
            for label, sample, color in samples:
                x = np.sort((sample - center) / sd)
                y = np.arange(1, len(x)+1) / len(x)
                axis.plot(x, y, label=label, color=color, linewidth=1.2)

            axis.set(xlim=(-5, 4), ylim=(0, 1), xlabel='MCMC SD units')
            if row == 0:
                axis.set_title(case['country'])
            if column == 0:
                axis.set_ylabel('North ' + functional + ' CDF')

    axes[0, 0].legend(frameon=False)
    save_figure(fig, 'regional_cdfs')

    fig, axes = plt.subplots(1, 3, figsize=(10.3, 3.4),
                              layout='constrained')
    for column, (axis, case) in enumerate(zip(axes, cases)):
        for method, label, color in METHODS:
            frame = case['frames'][method]
            axis.scatter(frame.lower_tail_content, frame.upper_tail_content,
                          s=5, alpha=.45, c=color, label=label,
                          rasterized=True)

        axis.axhline(.05, color='.5', linestyle=':', linewidth=.8)
        axis.axvline(.05, color='.5', linestyle=':', linewidth=.8)
        axis.plot(.025, .025, '*', color='black', markersize=8)
        axis.set(xlabel='Lower reference tail mass', title=case['country'])
        if column == 0:
            axis.set_ylabel('Upper reference tail mass')
        axis.set_xlim(0, max(.065, axis.get_xlim()[1]))

    axes[0].legend(frameon=False)
    save_figure(fig, 'station_tails')


def mesh_and_shift_figures(cases):
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 4.7),
                              layout='constrained')
    for axis, case in zip(axes, cases):
        source = ROOT / 'mesh' / case['country']
        with np.load(source / 'mesh.npz') as saved:
            vertices, triangles = saved['vertices'], saved['triangles']

        axis.triplot(vertices[:, 0], vertices[:, 1], triangles,
                      color='.65', linewidth=.22)
        geometry = read_json(source / 'design_geometry.geojson')
        for feature in geometry['features']:
            if feature['properties'].get('region') != 'land':
                continue
            shape = feature['geometry']
            polygons = (shape['coordinates']
                        if shape['type'] == 'MultiPolygon'
                        else [shape['coordinates']])
            rings = [np.asarray(ring)/1000 for poly in polygons
                     for ring in poly]
            axis.add_collection(LineCollection(rings, colors='.25',
                                                linewidths=.5))

        s = case['stations']
        axis.scatter(s.easting_km, s.northing_km, s=2, c='C0',
                      edgecolors='none', rasterized=True)
        axis.set_aspect('equal')
        axis.set_title(case['country'] + f' ({len(s):,} stations)')
        axis.set_axis_off()

    save_figure(fig, 'meshes')

    fig, axes = plt.subplots(2, 3, figsize=(10.3, 5.5),
                              layout='constrained')
    for column, case in enumerate(cases):
        for row, field in enumerate(['eta', 'mu']):
            index = 1 if field == 'eta' else 0
            frame = case['frames']['MQ']
            required = (frame['mcmc_' + field + '_mean']
                        - frame[field + '_mean'])
            computed = case['correction']['station_shift'][:, index]
            axis = axes[row, column]
            axis.scatter(required, computed, s=4, alpha=.5, c='C0',
                          rasterized=True)
            low = min(required.min(), computed.min())
            high = max(required.max(), computed.max())
            axis.plot([low, high], [low, high], '--', color='.3', linewidth=.8)
            if row == 1:
                axis.set_xlabel('MCMC mean minus L-MQ mean')
            if column == 0:
                symbol = r'$\eta$' if field == 'eta' else r'$\mu$'
                axis.set_ylabel('Calculated ' + symbol + ' shift')
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.yaxis.set_major_locator(MaxNLocator(4))
            if row == 0:
                axis.set_title(case['country'])

    save_figure(fig, 'corrections')


def local_spread(cases):
    fig, axes = plt.subplots(2, 3, figsize=(10.3, 5.5),
                              sharex=True, layout='constrained')
    records = []
    for column, case in enumerate(cases):
        with np.load(case['comparison'] / 'local_funnels.npz',
                     allow_pickle=True) as saved:
            samples = dict(saved)

        for row in range(2):
            axis = axes[row, column]
            station = case['design']['local_stations'][row]
            for method, label, color in [('MCMC', 'MCMC', 'black')] + METHODS:
                eta = samples[method+'_eta'][:, row]
                mu = samples[method+'_mu'][:, row]
                slope = np.cov(mu, eta)[0, 1] / eta.var(ddof=1)
                residual = mu - slope * (eta - eta.mean())
                groups = np.array_split(np.argsort(eta), 8)
                spreads = np.array([residual[g].std(ddof=1) for g in groups])
                axis.plot(np.arange(1, 9), spreads, color=color,
                           marker='o', markersize=3, linewidth=1, label=label)
                records.append(dict(dataset=case['country'], method=method,
                    station=station['station_name'], years=station['n_years'],
                    upper_lower_ratio=float(spreads[-1]/spreads[0])))

            title = station['station_name'].replace('-', ' ').title()
            axis.set_title(case['country'] + '\n' + title, fontsize=12)
            axis.set_xticks(np.arange(1, 9))
            if row == 1:
                axis.set_xlabel('Own-method log-scale rank bin')
            if column == 0:
                axis.set_ylabel('Detrended location SD')

    axes[0, 0].legend(frameon=False)
    save_figure(fig, 'local_spread')
    pd.DataFrame(records).to_csv(OUTPUT / 'local_spread.csv', index=False)


def supplementary_checks(cases):
    support, noise, regions, uplift = [], [], [], []
    for case in cases:
        country = case['country']
        for name, count in case['design']['regions'].items():
            regions.append([country, tex_escape(name), str(count)])

        benchmarks = pd.read_csv(case['comparison'] /
                                  'noise/regional_benchmarks.csv')
        selected = benchmarks.query('region == "north" and '
            'method == "TAYLOR_THIRD" and metric == "K" and '
            'law == "REFERENCE_BLOCK"')
        for row in selected.itertuples():
            noise.append([country, row.functional, f'{row.observed:.3f}',
                          f'{row.null_q025:.3f}--{row.null_q975:.3f}'])

        with np.load(ROOT / 'mesh' / country / 'data.npz') as saved:
            values, indices = saved['values'], saved['station_index']

        lower = np.full(len(case['stations']), np.inf)
        upper = np.full(len(case['stations']), -np.inf)
        np.minimum.at(lower, indices, values)
        np.maximum.at(upper, indices, values)
        shared = case['case'] / 'l_mq/shared_mq'
        mu = np.load(shared / 'mu.npy', mmap_mode='r')
        scale = np.load(shared / 'scale.npy', mmap_mode='r')
        xi = np.load(shared / 'xi.npy', mmap_mode='r')
        ell = np.log(-np.log1p(-.01))
        c100 = np.divide(np.expm1(-xi*ell), xi,
                         out=np.full_like(xi, -ell), where=xi != 0)
        column = list(case['functions']['region_names']).index('north')
        masks = np.load(case['comparison'] / 'region_masks.npz')['masks']
        mask = masks[column]
        for method, label, _ in METHODS:
            shift = (np.zeros((len(lower), 2)) if method == 'MQ'
                     else case['correction']['station_shift'])
            bad_draws, bad_pairs, north_draws = 0, 0, 0
            for first in range(0, len(mu), 256):
                last = min(first+256, len(mu))
                shape = xi[first:last, None]
                sigma = (scale[first:last] / c100[first:last, None]
                         * np.exp(shift[:, 1]))
                location = mu[first:last] + shift[:, 0]
                extreme = np.where(shape >= 0, lower, upper)
                bad = 1 + shape * (extreme-location) / sigma <= 0
                bad_draws += int(bad.any(axis=1).sum())
                bad_pairs += int(bad.sum())
                north_draws += int(bad[:, mask].any(axis=1).sum())

            support.append([country, label, str(bad_draws), str(bad_pairs),
                            str(north_draws)])
            frame = case['frames'][method]
            maximum = case['functions'][method+'_maximum'][:, column].mean()
            max_mean = frame.return_mean.to_numpy()[mask].max()
            uplift.append([country, label, f'{maximum:.3f}',
                           f'{max_mean:.3f}', f'{maximum-max_mean:.3f}'])

        maximum = case['reference']['regional_maximum'][:, column].mean()
        max_mean = case['reference']['means'][2, mask].max()
        uplift.append([country, 'MCMC', f'{maximum:.3f}',
                       f'{max_mean:.3f}', f'{maximum-max_mean:.3f}'])

    write_table('support', 'Approximate draws violating the observed-data '
        'GEV support at one or more stations, out of 20,000 draws. Pairs '
        'count station--draw combinations; North counts joint draws with '
        'a violating northern station. These draws are retained in the '
        'Gaussian approximation assessment, not silently rejected.',
        'tab:draw-support', ['Dataset', 'Method', 'Joint draws',
                             'Station--draw pairs', 'North draws'],
        support, 'llrrr')
    write_table('noise', 'Corrected northern CDF discrepancies and central '
        '95\\% finite-pool reference benchmarks. The benchmark compares '
        '20,000 IID rows from the pooled reference with an independently '
        'block-resampled reference. It measures simulation noise '
        'conditional on this reference, not a test of posterior truth.',
        'tab:noise-benchmarks', ['Dataset', 'Functional', 'TMC $K$',
                                'Benchmark interval'], noise, 'llrr')
    write_table('regions', 'Metadata-defined station sets. Latitude '
        'thirds partition stable latitude ranks; northern tenths use the '
        'ceiling of one tenth of the station count. UK north and south '
        'split projected northing at 700 km; its unprefixed northern '
        'third and tenth use projected northing ranks. Corsica uses '
        'department code 20. Sets overlap.', 'tab:regions',
        ['Dataset', 'Station set', 'Stations'], regions, 'llr')
    write_table('maximum_uplift', 'Northern maximum means and the largest '
        'station means. Their difference is the joint maximization '
        'contribution in equation~\\eqref{eq:maximum-uplift}. Units are '
        'mm, degrees Celsius, and cm. Approximate station means are '
        'analytic; maximum means use joint draws.', 'tab:maximum-uplift',
        ['Dataset', 'Method', '$\\E[\\max Z_i]$',
         '$\\max\\E[Z_i]$', 'Difference'], uplift, 'llrrr')


def canada_history(case):
    rows = []
    history = read_json(case['case'] / 'mcmc/convergence_history.json')
    for item in history:
        d = item['all_sampler_parameters']
        rows.append([f"{item['samples_per_chain']:,}",
                     f"{d['max_rhat']:.4f}",
                     f"{d['min_bulk_ess']:.0f}",
                     f"{d['min_tail_ess']:.0f}", str(d['failed']),
                     'Pass' if item['passed'] else 'Fail'])

    segment_dirs = [ROOT / path for path in case['manifest']['segments']]
    timers = [read_json(path / 'metadata.json')['timing']['sampler_total_s']
              for path in segment_dirs]
    np.testing.assert_allclose(sum(timers),
        case['summary']['timing']['sampler_total_s'], rtol=1e-12)
    write_table('canada_history', 'Canada cumulative retained-run checks. '
        'Failed counts are diagnostic rows, including duplicated log and '
        'natural scales, rather than distinct model parameters. '
        'Warmup occurs only '
        'before the initial segment.', 'tab:canada-segments',
        ['Draws/chain', '$\\max\\rh$', 'Min bulk', 'Min tail',
         'Failed rows', 'Screen'], rows, 'rrrrrl')


def main():
    global REFERENCE_FAILURES
    for folder in ['figures', 'tables']:
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)

    cases = [load_case(country) for country in COUNTRIES]
    REFERENCE_FAILURES = [case['country'] for case in cases
                          if not case['summary']['diagnostic_screen_passed']]
    cohort_cost_tables(cases)
    comparison_tables(cases)
    mean_and_regional_figures(cases)
    mesh_and_shift_figures(cases)
    local_spread(cases)
    supplementary_checks(cases)
    canada_history(cases[-1])

    source_files = []
    for case in cases:
        source_files += [case['case'] / f for f in [
            'mcmc/summary.json', 'mcmc/convergence_history.json',
            'mcmc/final_verification.json', 'l_mq/baseline_report.json',
            'l_mq_tmc/TAYLOR_THIRD_report.json',
            'comparison/evaluation_complete.json',
            'comparison/MQ_station_accuracy.csv',
            'comparison/TAYLOR_THIRD_station_accuracy.csv',
            'comparison/regional_accuracy.csv',
            'comparison/analysis_design.json']]

    ledger = {str(p.relative_to(ROOT)):
              hashlib.sha256(p.read_bytes()).hexdigest()
              for p in source_files}
    report = dict(countries=COUNTRIES, input_sha256=ledger,
        reference_diagnostic_screens_passed={case['country']:
            case['summary']['diagnostic_screen_passed'] for case in cases},
        all_reference_screens_passed=not REFERENCE_FAILURES,
        checks=['Completed MCMC and evaluation markers',
                'Matching model fingerprints and station order',
                'All station standardized errors recomputed',
                'All regional CDF distances recomputed from joint draws',
                'Exact analytic return-mean shift identity',
                'Canada cumulative sampler time equals segment sum'],
        reference_draws_per_chain={c['country']:
                                   c['summary']['samples_per_chain']
                                   for c in cases}, approximation_draws=20000,
        seed=0, uses_mcmc_for_approximation_fitting=False)
    (OUTPUT / 'validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'input_sha256'},
                     indent=2))


if __name__ == '__main__':
    main()
