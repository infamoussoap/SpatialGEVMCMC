"""Build manuscript assets from the completed Edinburgh comparison."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import textwrap

import arviz as az
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams['text.usetex'] = True


ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'nuts_comparison'
COMPARISON = HERE / 'comparison'
BASELINE = HERE / 'mcmc'
OUTPUT = ROOT / 'paper_support/nuts_assets'
METHODS = ['LR-SOL', 'NUTS']
ESTIMANDS = 838
COMPARISONS = 4 * (ESTIMANDS - 5) + 3 * 5
METHOD_LABELS = {'LR-SOL': 'LR-S-HMC', 'NUTS': 'NUTS'}
HYPERPARAMETERS = ['rho_mu', 'tau_mu', 'rho_eta', 'tau_eta', 'xi']
SYMBOLS = dict(rho_mu=r'$\rho_\mu$', tau_mu=r'$\tau_\mu$',
               rho_eta=r'$\rho_\eta$', tau_eta=r'$\tau_\eta$', xi=r'$\xi$')


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)

    return digest.hexdigest()


def tex_escape(value):
    escapes = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
               '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
               '^': r'\textasciicircum{}', '\\': r'\textbackslash{}'}
    return ''.join(escapes.get(char, char) for char in str(value))


def close(actual, expected):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-11,
                        abs_tol=1e-12), (actual, expected)


def number(value):
    if value is None or value == '':
        return math.nan
    return float(value)


def display_number(value, places):
    value = number(value)
    if math.isnan(value):
        return '--'
    if math.isinf(value):
        return r'$\infty$' if value > 0 else r'$-\infty$'
    return f'{value:.{places}f}'


def table_panel(columns, rows, alignment, heading=None):
    lines = []
    if heading:
        lines += [r'\par\smallskip', r'\textit{' + heading + r'}\par',
                  r'\smallskip']

    lines += [r'\begin{tabular*}{\linewidth}',
              r'{@{\extracolsep{\fill}}' + alignment + r'@{}}',
              r'\toprule', ' & '.join(columns) + r'\\', r'\midrule']
    lines += [' & '.join(map(str, row)) + r'\\' for row in rows]
    lines += [r'\bottomrule', r'\end{tabular*}']
    return lines


def write_table(name, caption, panels):
    lines = [r'\begin{table}[htbp]', r'\centering\small',
             r'\setlength{\tabcolsep}{4pt}', r'\caption{']
    lines += textwrap.wrap(caption, width=77, break_long_words=False,
                           break_on_hyphens=False)
    lines += ['}', r'\label{tab:nuts-' + name + '}']
    for panel in panels:
        lines += table_panel(**panel)

    lines += [r'\end{table}', '']
    (OUTPUT / 'tables' / (name + '.tex')).write_text('\n'.join(lines))


def load_evidence():
    files = {
        'input_identity': HERE / 'input_identity.json',
        'export': HERE / 'stan_export_metadata.json',
        'comparison': COMPARISON / 'summary.json',
        'cost': COMPARISON / 'comparison_table.csv',
        'coordinates': COMPARISON / 'sampler_coordinate_diagnostics.csv',
        'posterior': COMPARISON / 'posterior_summary.csv',
        'hyperparameters': COMPARISON / 'hyperparameters_summary.csv',
        'differences': COMPARISON / 'posterior_differences.csv',
        'sensitivity': COMPARISON / 'batch_sensitivity.csv',
        'review': COMPARISON / 'completion_review.json',
        'efficiency': COMPARISON / 'efficiency_by_group.csv',
        'nuts': HERE / 'rstan_full/summary.json',
        'nuts_configuration': HERE / 'rstan_full/configuration.json',
        'nuts_manifest': HERE / 'rstan_full/draw_manifest.json',
        'nuts_metadata': HERE / 'rstan_full/posterior/metadata.json',
        'lrsol': BASELINE / 'summary.json',
        'lrsol_final': BASELINE / 'final_verification.json',
        'lrsol_manifest': BASELINE / 'posterior/draw_manifest.json',
        'lrsol_metadata': BASELINE / 'posterior/metadata.json',
        'figure': COMPARISON / 'posterior_agreement.pdf'
    }
    evidence = {}
    for key, path in files.items():
        if path.suffix == '.json':
            evidence[key] = read_json(path)
        elif path.suffix == '.csv':
            evidence[key] = read_csv(path)

    return evidence, files


def verify_sources(evidence, files):
    expected = {}

    def add_expected(relative, checksum, parent=HERE):
        path = Path(relative)
        if not path.is_absolute():
            path = (ROOT / path if path.parts[0] == 'nuts_comparison'
                    else parent / path)
        path = path.resolve()
        if not path.is_relative_to(HERE.resolve()):
            raise ValueError('Source lies outside the comparison: '
                             + str(path))
        previous = expected.get(path)
        if previous is not None and previous != checksum:
            raise ValueError('Conflicting source hashes: ' + str(path))
        expected[path] = checksum
        files['verified:' + str(path.relative_to(HERE))] = path

    sources = [evidence['input_identity']['protected_sha256'],
               evidence['export']['source_sha256'],
               evidence['comparison']['source_sha256'],
               evidence['nuts_configuration']['source_sha256'],
               evidence['nuts']['convergence']['source_csv_sha256']]
    for group in sources:
        for relative, checksum in group.items():
            add_expected(relative, checksum)

    manifest_files = [HERE / 'rstan_full' / relative
        for segment in evidence['nuts_manifest']['segments']
        for relative in segment['chain_files']]
    if any(path.resolve() not in expected for path in manifest_files):
        raise ValueError('A retained CSV has no recorded assessment hash')

    records = {}
    for path in set(files.values()):
        checksum = sha256(path)
        recorded = expected.get(path.resolve())
        if recorded is not None and checksum != recorded:
            raise ValueError('Current source checksum differs: ' + str(path))
        records[str(path.relative_to(ROOT))] = dict(
            sha256=checksum, recorded_sha256=recorded,
            recorded_hash_verified=recorded is not None)

    return records


def verify_identity(evidence):
    nuts = evidence['nuts']
    config = evidence['nuts_configuration']
    fingerprint = evidence['comparison']['model_fingerprint']
    names = ['input_identity', 'export', 'nuts_configuration',
             'nuts_manifest', 'nuts_metadata', 'lrsol_final', 'lrsol_metadata']
    if any(evidence[name]['model_fingerprint'] != fingerprint
           for name in names):
        raise ValueError('Edinburgh source targets differ')
    if not (nuts['complete'] and evidence['lrsol']['complete']):
        raise ValueError('One or more comparison runs are incomplete')
    if nuts['chains'] != 4 or evidence['lrsol']['chains'] != 4:
        raise ValueError('The comparison requires four chains per method')
    if not (nuts['warmup_per_chain'] == config['warmup'] == 5000
            and nuts['retained_per_chain'] == 5000
            and config['initial_samples'] == config['maximum_samples']
            == evidence['nuts_manifest']['retained_per_chain'] == 5000):
        raise ValueError('NUTS requires exactly 5000 warmup and retained')
    count = evidence['lrsol']['retained_per_chain']
    if evidence['lrsol_manifest']['valid_draws_per_chain'] != count:
        raise ValueError('LR-S-HMC retained manifests differ')
    if (config['adapt_delta'] != .995 or config['metric'] != 'dense_e'
            or config['init'] != 'MAP'):
        raise ValueError('NUTS initialization or integration settings differ')

    segments = evidence['nuts_manifest']['segments']
    if (sum(segment['samples'] for segment in segments) != 5000
            or sum(segment['warmup'] for segment in segments) != 5000
            or any(len(segment['chain_files']) != 4 for segment in segments)):
        raise ValueError('NUTS segment inventory differs from the protocol')

    return dict(model_fingerprint=fingerprint, chains=4,
        lrsol_retained_per_chain=count, nuts_retained_per_chain=5000,
        nuts_warmup_per_chain=5000, adapt_delta=config['adapt_delta'],
        metric=config['metric'], initialization=config['init'],
        lrsol_warmup=evidence['lrsol']['burnin_iterations'],
        lrsol_diagnostic_screen_passed=evidence['lrsol'][
            'diagnostic_screen_passed'],
        nuts_diagnostic_screen_passed=nuts['diagnostic_screen_passed'],
        source_directory=str(HERE.relative_to(ROOT)))


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    valid = np.flatnonzero(np.isfinite(pvalues))
    order = valid[np.argsort(pvalues[valid])]
    adjusted = np.maximum.accumulate(
        pvalues[order] * np.arange(len(order), 0, -1))
    result = np.full(len(pvalues), np.nan)
    result[order] = np.minimum(adjusted, 1)
    return result


def hyperparameter_quantiles(evidence):
    """Compute moment-free summaries and MCSEs from protected raw draws."""
    summaries, batch_errors = [], []
    probabilities = [('q025', .025), ('median', .5), ('q975', .975)]
    for method, folder in [('LR-SOL', 'mcmc'), ('NUTS', 'rstan_full')]:
        base = HERE / folder / 'posterior'
        values = np.concatenate((np.load(base / 'hyper_samples.npy'),
            np.load(base / 'xi_samples.npy')[..., None]), axis=-1)
        expected = (4, evidence['lrsol' if method == 'LR-SOL' else 'nuts']
                    ['retained_per_chain'], len(HYPERPARAMETERS))
        if values.shape != expected:
            raise ValueError('Unexpected hyperparameter draw inventory')

        for statistic, probability in probabilities:
            quantile = np.quantile(values, probability, axis=(0, 1))
            mcse = az.mcse(values, method='quantile', prob=probability)
            for i, parameter in enumerate(HYPERPARAMETERS):
                summaries.append(dict(method=method, parameter=parameter,
                    statistic=statistic, probability=probability,
                    estimate=float(quantile[i]), mcse=float(mcse[i])))

            nearby = np.quantile(values, [probability - .005,
                                         probability + .005], axis=(0, 1))
            width = nearby[1] - nearby[0]
            for batches in [20, 40, 80]:
                length = values.shape[1] // batches
                part = values[:, :batches * length]
                influence = (part <= quantile) * width / .01
                means = influence.reshape(4, batches, length, 5).mean(2)
                means = means.reshape(-1, 5)
                error = means.std(0, ddof=1) / np.sqrt(len(means))
                for i, parameter in enumerate(HYPERPARAMETERS):
                    batch_errors.append(dict(method=method,
                        parameter=parameter, statistic=statistic,
                        batches_per_chain=batches, draws_per_batch=length,
                        mcse=float(error[i])))

    differences, batch_differences = [], []
    for parameter in HYPERPARAMETERS:
        for statistic, _ in probabilities:
            pair = {row['method']: row for row in summaries
                    if row['parameter'] == parameter
                    and row['statistic'] == statistic}
            a, b = pair['LR-SOL'], pair['NUTS']
            combined = np.hypot(a['mcse'], b['mcse'])
            difference = a['estimate'] - b['estimate']
            z = difference / combined
            record = dict(group='hyperparameters', parameter=parameter,
                statistic=statistic, lr_sol=a['estimate'], nuts=b['estimate'],
                difference=difference, lr_sol_mcse=a['mcse'],
                nuts_mcse=b['mcse'], combined_mcse=combined,
                standardized_difference=z,
                pvalue_normal_approx=math.erfc(abs(z) / math.sqrt(2)))
            differences.append(record)
            for batches in [20, 40, 80]:
                errors = {row['method']: row['mcse'] for row in batch_errors
                          if row['parameter'] == parameter
                          and row['statistic'] == statistic
                          and row['batches_per_chain'] == batches}
                combined = np.hypot(errors['LR-SOL'], errors['NUTS'])
                batch_differences.append(dict(record,
                    batches_per_chain=batches, combined_batch_mcse=combined,
                    batch_standardized_difference=difference / combined))

    for row in evidence['hyperparameters']:
        selected = [item for item in summaries
                    if item['method'] == row['method']
                    and item['parameter'] == row['parameter']]
        for item in selected:
            if item['statistic'] != 'median':
                close(row[item['statistic']], item['estimate'])
            row[item['statistic']] = item['estimate']

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [('hyper_quantile_summary', summaries),
                       ('hyper_quantile_batch_mcse', batch_errors)]:
        with (OUTPUT / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return differences, batch_differences


def manuscript_evidence(evidence):
    """Exclude unbounded mesh functionals from the manuscript inventory."""
    original = {name: len(evidence[name]) for name in
                ['posterior', 'differences', 'sensitivity', 'efficiency']}
    excluded = sorted({row['parameter'] for row in evidence['posterior']
                       if row['group'] == 'regional_spatial'})
    if excluded != ['area_average_z100', 'spatial_maximum_z100']:
        raise ValueError('Unexpected excluded spatial-functional inventory')

    # Validate the complete saved assessment before selecting its subset.
    for row in evidence['cost']:
        full = [x for x in evidence['coordinates'] + evidence['posterior']
                if x['method'] == row['method']]
        for source, target, reducer in [
                ('rhat', 'max_rhat', max),
                ('ess_bulk', 'min_bulk_ess', min),
                ('ess_tail', 'min_tail_ess', min)]:
            close(row[target], reducer(number(x[source]) for x in full))

    for review in evidence['review']['batch_mcse']:
        rows = [row for row in evidence['sensitivity']
                if int(row['batches_per_chain']) == review[
                    'batches_per_chain']]
        close(max(abs(number(row['batch_standardized_difference']))
                  for row in rows), review['maximum_abs_difference'])
        if sum(number(row['batch_holm_pvalue']) < .05 for row in rows
               ) != review['global_holm_rejections']:
            raise ValueError('Full batch-MCSE rejection counts disagree')

    for name in original:
        evidence[name] = [row for row in evidence[name]
                          if row['group'] != 'regional_spatial']

    hyper, hyper_batches = hyperparameter_quantiles(evidence)
    evidence['differences'] = [row for row in evidence['differences']
                               if row['group'] != 'hyperparameters']
    evidence['differences'] += hyper
    evidence['sensitivity'] = [row for row in evidence['sensitivity']
                               if row['group'] != 'hyperparameters']
    evidence['sensitivity'] += hyper_batches

    if len(evidence['differences']) != COMPARISONS:
        raise ValueError('Incomplete manuscript comparison inventory')
    adjusted = holm_adjust([number(row['pvalue_normal_approx'])
                            for row in evidence['differences']])
    for row, value in zip(evidence['differences'], adjusted):
        row['holm_pvalue_all'] = float(value)
        row['holm_significant_0_05'] = bool(value < .05)

    for batches in [20, 40, 80]:
        rows = [row for row in evidence['sensitivity']
                if int(row['batches_per_chain']) == batches]
        adjusted = holm_adjust([
            math.erfc(abs(number(row['batch_standardized_difference']))
                      / math.sqrt(2)) for row in rows])
        for row, value in zip(rows, adjusted):
            row['batch_holm_pvalue'] = float(value)

    for row in evidence['cost']:
        full = [x for x in evidence['coordinates'] + evidence['posterior']
                if x['method'] == row['method']]
        for source, target, reducer in [
                ('rhat', 'max_rhat', max),
                ('ess_bulk', 'min_bulk_ess', min),
                ('ess_tail', 'min_tail_ess', min)]:
            row[target] = reducer(number(x[source]) for x in full)

    columns = ['group', 'parameter', 'statistic', 'station_name', 'lr_sol',
               'nuts', 'difference', 'combined_mcse',
               'standardized_difference', 'pvalue_normal_approx', 'holm_pvalue_all',
               'holm_significant_0_05']
    with (OUTPUT / 'agreement.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(evidence['differences'])

    return dict(original_rows=original, excluded_parameters=excluded,
                retained_estimands=ESTIMANDS,
                retained_comparisons=COMPARISONS,
                hyperparameter_summaries=['median', 'q025', 'q975'],
                hyperparameter_moments_assumed=False,
                raw_summaries_modified=False)


def cost_table(evidence):
    rows, rates, checks = [], [], {}
    for row in evidence['cost']:
        method = row['method']
        coordinates = [x for x in evidence['coordinates']
                       if x['method'] == method]
        posterior = [x for x in evidence['posterior']
                     if x['method'] == method]
        assert len(coordinates) == 205 and len(posterior) == ESTIMANDS

        full = coordinates + posterior
        for column, reducer in [('rhat', max), ('ess_bulk', min),
                                ('ess_tail', min)]:
            name = {'rhat': 'max_rhat', 'ess_bulk': 'min_bulk_ess',
                    'ess_tail': 'min_tail_ess'}[column]
            close(row[name], reducer(float(x[column]) for x in full))

        bulk = median(float(x['ess_bulk']) for x in coordinates)
        tail = median(float(x['ess_tail']) for x in coordinates)
        for kind, value in [('bulk', bulk), ('tail', tail)]:
            close(row['median_' + kind + '_ess_per_s'],
                  value / float(row['runtime_s']))
            close(row['median_' + kind + '_ess_per_sampling_s'],
                  value / float(row['sampling_s']))

        expected_count = (evidence['nuts']['retained_per_chain']
            if method == 'NUTS' else evidence['lrsol'][
                'retained_per_chain'])
        assert int(row['retained_per_chain']) == expected_count
        divergences = row['divergences'] if method == 'NUTS' else 'N/A'
        label = tex_escape(METHOD_LABELS[method])
        rows.append([label, f"{float(row['runtime_s']):.2f}",
                     f"{float(row['sampling_s']):.2f}",
                     f"{float(row['max_rhat']):.4f}",
                     f"{float(row['min_bulk_ess']):.0f}",
                     f"{float(row['min_tail_ess']):.0f}", divergences])
        rates.append([label, f'{bulk:.0f}', f'{tail:.0f}']
                     + [f'{float(row[key]):.2f}' for key in [
                         'median_bulk_ess_per_s', 'median_tail_ess_per_s',
                         'median_bulk_ess_per_sampling_s',
                         'median_tail_ess_per_sampling_s']])
        checks[method] = dict(common_coordinates=205,
                              derived_quantities=ESTIMANDS,
                              median_bulk_ess=bulk, median_tail_ess=tail,
                              total_s=float(row['runtime_s']),
                              sampling_s=float(row['sampling_s']))

    lr_timing = evidence['lrsol_final']
    close(checks['LR-SOL']['total_s'], lr_timing['whole_job_elapsed_s'])
    close(checks['LR-SOL']['sampling_s'],
          lr_timing['sampler_timing']['sampling_wall_s'])
    close(checks['NUTS']['total_s'], evidence['nuts']['controller_wall_s'])
    close(checks['NUTS']['sampling_s'],
          max(x['sampling_s'] for x in evidence['nuts']['chain_timing']))

    caption = (
        'Edinburgh comparison in wall-clock seconds; NUTS sampling time '
        'is that of the slowest chain. Diagnostic extrema cover 205 '
        'common sampler coordinates and 838 reported natural-scale or '
        'derived quantities. Medians and ESS rates use only the 205 '
        'common coordinates; ESS may exceed the retained count under '
        'negative autocorrelation. Divergences are not applicable to '
        'LR-S-HMC.')
    panels = [dict(columns=['Method', r'\shortstack{Total\\(s)}',
                           r'\shortstack{Sampling\\(s)}',
                           r'$\max\widehat R$',
                           r'\shortstack{Min.\\bulk ESS}',
                           r'\shortstack{Min.\\tail ESS}', 'Div.'],
                   rows=rows, alignment='lrrrrrr'),
              dict(columns=['Method', r'\shortstack{Median\\bulk ESS}',
                            r'\shortstack{Median\\tail ESS}',
                            r'\shortstack{Bulk ESS\\/total s}',
                            r'\shortstack{Tail ESS\\/total s}',
                            r'\shortstack{Bulk ESS\\/sampling s}',
                            r'\shortstack{Tail ESS\\/sampling s}'],
                   rows=rates, alignment='lrrrrrr',
                   heading='Common-coordinate efficiency')]
    write_table('cost', caption, panels)
    return checks


def hyperparameter_table(evidence):
    rows = []
    for parameter in HYPERPARAMETERS:
        differences = [x for x in evidence['differences']
                       if x['group'] == 'hyperparameters'
                       and x['parameter'] == parameter]
        assert len(differences) == 3
        maximum = max(abs(float(x['standardized_difference']))
                      for x in differences)
        places = {'tau_eta': 4, 'xi': 5}.get(parameter, 2)
        for index, method in enumerate(METHODS):
            selected = [x for x in evidence['hyperparameters']
                        if x['method'] == method
                        and x['parameter'] == parameter]
            assert len(selected) == 1
            values = [f'{float(selected[0][key]):.{places}f}'
                      for key in ['median', 'q025', 'q975']]
            rows.append([SYMBOLS[parameter] if index == 0 else '',
                         tex_escape(METHOD_LABELS[method])] + values
                        + [f'{maximum:.3f}' if index == 0 else ''])

    caption = (
        'Natural-scale hyperparameter posterior medians and quantiles '
        'from the '
        'four-chain comparison. Ranges are in km, '
        r'$\tau_\mu$ is in mm, and $\tau_\eta$ and $\xi$ are dimensionless. '
        'The interval endpoints are posterior percentiles. For each '
        'method pair, the final column gives the maximum absolute '
        'standardized difference across the median and two endpoints '
        r'from Eq.~\eqref{eq:nuts-standardized-difference}, using the saved '
        'primary MCSE estimates.')
    columns = ['Parameter', 'Method', 'Median', r'$q_{.025}$',
               r'$q_{.975}$', r'Max. $|z|$']
    write_table('hyperparameters', caption,
                [dict(columns=columns, rows=rows, alignment='llrrrr')])


def diagnostics_table(evidence):
    diagnostics = evidence['nuts']['convergence']['nuts']
    rows = []
    for row in diagnostics['by_chain']:
        rows.append([row['chain'], row['divergences'],
                     row['tree_depth_limit_hits'], row['maximum_tree_depth'],
                     display_number(row['final_step_size'], 5),
                     display_number(row['mean_acceptance'], 3),
                     display_number(row['energy_bfmi'], 3)])

    count = sum(row['divergences'] for row in diagnostics['by_chain'])
    if count != diagnostics['divergences']:
        raise ValueError('Chain and aggregate divergence counts differ')
    caption = (
        'Retained-phase NUTS diagnostics after 5,000 warmup iterations '
        'per chain, with target acceptance 0.995 and tree-depth limit 10. '
        'All four chains retain 5,000 draws. Step size is the final '
        'adapted value; acceptance is the mean acceptance statistic; '
        'BFMI is the energy Bayesian fraction of missing information. '
        f'The retained transitions contain {count:,} divergences. '
        'A dash denotes an unavailable diagnostic. Sampler warnings are '
        'assessed separately from the rank-normalized '
        r'$\widehat R$ and ESS screens.')
    columns = ['Chain', 'Div.', r'\shortstack{Depth-limit\\hits}',
               r'\shortstack{Maximum\\depth}', 'Step size',
               'Acceptance', 'BFMI']
    write_table('diagnostics', caption,
                [dict(columns=columns, rows=rows, alignment='rrrrrrr')])


def pilots_table(evidence):
    records = read_json(HERE / 'pilots/summary.json')
    targets = [.8, .9, .95, .995]
    fingerprint = evidence['input_identity']['model_fingerprint']
    if not records['complete'] or [
            row['adapt_delta'] for row in records['rows']] != targets:
        raise ValueError('Incomplete matched NUTS tuning sequence')

    rows = []
    for record in records['rows']:
        if (record['model_fingerprint'] != fingerprint
                or record['retained_transitions'] != 20000):
            raise ValueError('Inconsistent pilot target or retained count')

        target = record['adapt_delta']
        folder = (HERE / 'rstan_full' if target == .995 else
                  HERE / 'pilots' / f'adapt_delta_{round(100 * target):03d}')
        summary = read_json(folder / 'summary.json')
        diagnostics = summary['convergence']
        if record['divergences'] != diagnostics['nuts']['divergences']:
            raise ValueError('Pilot divergence counts disagree')
        screen = diagnostics['all_sampler_parameters']
        status = 'Pass' if summary['diagnostic_screen_passed'] else 'Fail'
        rows.append([target, f"{record['divergences']:,}",
                     f"{100 * record['divergence_rate']:.3f}",
                     f"{screen['max_rhat']:.4f}",
                     f"{screen['min_bulk_ess']:.0f}",
                     f"{screen['min_tail_ess']:.0f}",
                     status])

    caption = ('Matched Edinburgh NUTS runs. Each target uses four chains '
               'with 5,000 warmup and 5,000 retained draws each. Divergences '
               'refer to retained draws. Rank and ESS extrema use the saved '
               'sampler-coordinate inventory.')
    columns = ['Target', 'Div.', r'Rate (\%)', r'$\max\widehat R$',
               'Min bulk', 'Min tail', 'Screen']
    write_table('pilots', caption,
                [dict(columns=columns, rows=rows, alignment='rrrrrrl')])


def sensitivity_table(evidence):
    rows, checks = [], []
    for batches in [20, 40, 80]:
        selected = [row for row in evidence['sensitivity']
                    if int(row['batches_per_chain']) == batches]
        if len(selected) != COMPARISONS:
            raise ValueError('Incomplete batch-MCSE comparison inventory')
        available = [row for row in selected if math.isfinite(
            number(row['batch_standardized_difference']))]
        largest = max(available, default=None,
            key=lambda row: abs(number(row['batch_standardized_difference'])))
        maximum = (abs(number(largest['batch_standardized_difference']))
                   if largest else math.nan)
        hyper = max((abs(number(row['batch_standardized_difference']))
                     for row in available
                     if row['group'] == 'hyperparameters'), default=math.nan)
        rejected = sum(number(row['batch_holm_pvalue']) < .05
                       for row in available)
        signed = (number(largest['batch_standardized_difference'])
                  if largest else math.nan)
        pvalue = (number(largest['batch_holm_pvalue'])
                  if largest else math.nan)
        rows.append([batches, display_number(maximum, 3),
                     display_number(hyper, 3),
                     f'{signed:+.3f}' if math.isfinite(signed) else '--',
                     display_number(pvalue, 3), rejected])
        checks.append(dict(batches_per_chain=batches,
            comparisons=len(selected), available_comparisons=len(available),
            maximum_abs_z=maximum if math.isfinite(maximum) else None,
            maximum_hyper_abs_z=hyper if math.isfinite(hyper) else None,
            global_holm_rejections=rejected,
            unavailable_comparisons=len(selected) - len(available),
            largest_parameter=largest['parameter'] if largest else None,
            largest_statistic=largest['statistic'] if largest else None,
            largest_station_name=largest.get('station_name', '')
            if largest else None))

    caption = (
        'Batch-MCSE sensitivity over 3,347 paired comparisons at each '
        'batch count: 833 station or network quantities contribute '
        'means, SDs, and interval endpoints, while five hyperparameters '
        r'contribute medians and 95\% interval endpoints. '
        'Standardized differences divide '
        'LR-S-HMC minus NUTS by the root-sum-square batch MCSE. The signed '
        'maximum and its globally Holm-adjusted p-value concern the '
        'comparison attaining the largest absolute discrepancy at each '
        'batch count. '
        'Holm adjustment uses comparisons with available p-values and '
        'significance level 0.05. Absence of rejections does not establish '
        'posterior equivalence.')
    columns = [r'\shortstack{Batches\\per chain}',
               r'\shortstack{Overall\\max. $|z|$}',
               r'\shortstack{Hyperparameter\\max. $|z|$}',
               r'\shortstack{Signed\\maximum $z$}',
               r'\shortstack{Maximum\\Holm $p$}',
               r'\shortstack{Global Holm\\rejections}']
    write_table('sensitivity', caption,
                [dict(columns=columns, rows=rows, alignment='rrrrrr')])
    return checks


def efficiency_table(evidence):
    groups = [('hyperparameters', 'Hyperparameters'),
              ('station_mu', r'Station $\mu$'),
              ('station_eta', r'Station $\eta$'),
              ('station_z100', r'Station $z_{100}$'),
              ('regional_network', 'Network functionals')]
    panels = []
    for basis, heading in [('total', 'Per whole-job second')]:
        rows = []
        for group, label in groups:
            selected = {x['method']: x for x in evidence['efficiency']
                        if x['group'] == group}
            assert set(selected) == set(METHODS)
            bulk = 'median_bulk_ess_per_' + basis + '_s'
            tail = 'median_tail_ess_per_' + basis + '_s'
            values = [float(selected[method][key]) for method in METHODS
                      for key in [bulk, tail]]
            ratios = [values[0] / values[2], values[1] / values[3]]
            rows.append([label, selected['LR-SOL']['parameters']]
                        + [f'{value:.2f}' for value in values]
                        + [f'{value:.1f}' for value in ratios])

        columns = ['Group', '$n$', r'\shortstack{LR-S-HMC\\bulk}',
                   r'\shortstack{LR-S-HMC\\tail}',
                   r'\shortstack{NUTS\\bulk}',
                   r'\shortstack{NUTS\\tail}',
                   r'\shortstack{Bulk\\ratio}',
                   r'\shortstack{Tail\\ratio}']
        panels.append(dict(columns=columns, rows=rows, alignment='lrrrrrrr',
                           heading=heading))

    caption = (
        'Median bulk and tail ESS per second within each reported '
        'natural-scale or derived-quantity group; $n$ is the number '
        'of quantities. Ratios are LR-S-HMC divided by NUTS, using '
        'whole-job elapsed time. Ratios using retained-phase sampling '
        'time differ by at most 0.1 at the reported precision. '
        'These are observed efficiency summaries, '
        'not a benchmark at established matched posterior accuracy.')
    write_table('efficiency', caption, panels)


def plot_agreement(evidence):
    colors = {'station_mu': '#1f6b96', 'station_eta': '#39906a',
              'station_z100': '#b06a2f'}
    labels = {'station_mu': r'$\mu$ (mm)',
              'station_eta': r'$\eta=\log\sigma$',
              'station_z100': r'$z_{100}$ (mm)'}
    plt.rcParams.update({'font.size': 10, 'font.family': 'serif',
                         'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6))
    fig.subplots_adjust(top=.89, bottom=.14, left=.08, right=.98,
                        hspace=.35, wspace=.30)

    for column, group in enumerate(colors):
        a = [row for row in evidence['posterior']
             if row['method'] == 'LR-SOL' and row['group'] == group]
        b = {row['parameter']: row for row in evidence['posterior']
             if row['method'] == 'NUTS' and row['group'] == group}
        assert len(a) == len(b) == 277
        b = [b[row['parameter']] for row in a]

        for row, statistic in enumerate(['mean', 'sd']):
            axis = axes[row, column]
            x = np.array([float(item[statistic]) for item in b])
            y = np.array([float(item[statistic]) for item in a])
            xerr = np.array([float(item['mcse_' + statistic]) for item in b])
            yerr = np.array([float(item['mcse_' + statistic]) for item in a])
            axis.errorbar(x, y, xerr=1.96 * xerr, yerr=1.96 * yerr,
                          fmt='none', ecolor=colors[group], alpha=.18,
                          lw=.5)
            axis.scatter(x, y, s=12, color=colors[group], alpha=.7,
                         edgecolors='none', rasterized=True)
            low = min((x - 1.96 * xerr).min(),
                      (y - 1.96 * yerr).min())
            high = max((x + 1.96 * xerr).max(),
                       (y + 1.96 * yerr).max())
            margin = .06 * (high - low)
            limits = (low - margin, high + margin)
            axis.plot(limits, limits, color='#555555', lw=1,
                      linestyle='--')
            axis.set(xlim=limits, ylim=limits, aspect='equal',
                     xlabel='NUTS posterior ' + statistic)
            if column == 0:
                axis.set_ylabel(METHOD_LABELS['LR-SOL']
                                + ' posterior ' + statistic)

            if row == 0:
                axis.set_title(labels[group])

            axis.grid(alpha=.15)

    fig.suptitle('Edinburgh: 100 vertices, 205 parameters, 277 stations',
                 fontsize=13, y=.98)
    fig.text(.5, .035, r'Dashed: identity. Bars: $\pm 1.96$ Monte Carlo SE.',
             ha='center', fontsize=9, color='#555555')
    paths = [OUTPUT / 'figures' / f'posterior_agreement.{extension}'
             for extension in ['pdf', 'png']]
    for path in paths:
        fig.savefig(path, dpi=220)

    plt.close(fig)
    return paths


def main():
    evidence, files = load_evidence()
    identity = verify_identity(evidence)
    sources = verify_sources(evidence, files)
    selection = manuscript_evidence(evidence)

    for directory in ['tables', 'figures']:
        (OUTPUT / directory).mkdir(parents=True, exist_ok=True)

    medians = cost_table(evidence)
    hyperparameter_table(evidence)
    diagnostics_table(evidence)
    pilots_table(evidence)
    sensitivity = sensitivity_table(evidence)
    efficiency_table(evidence)

    figures = plot_agreement(evidence)
    assets = (sorted((OUTPUT / 'tables').glob('*.tex')) + figures
              + [OUTPUT / 'agreement.csv']
              + sorted(OUTPUT.glob('hyper_quantile_*.csv')))
    provenance = dict(
        source_run=identity, source_files=sources,
        all_recorded_current_source_hashes_verified=True,
        posterior_draw_hashes_verified=True,
        nuts_retained_chain_csv_hashes_verified=True,
        figure_copied_without_modification=False,
        figure_regenerated_from='comparison/posterior_summary.csv',
        figure_text_rendering='LaTeX via Matplotlib text.usetex',
        diagnostic_extrema_scope='205 coordinates plus 838 summaries',
        manuscript_selection=selection,
        efficiency_median_scope='205 common unconstrained coordinates',
        efficiency_median_crosscheck=medians,
        batch_mcse_crosscheck=sensitivity,
        posterior_agreement_established=False,
        sampler_outputs_modified=False,
        assets={str(path.relative_to(OUTPUT)): sha256(path)
                for path in assets},
        generator_sha256=sha256(Path(__file__)))
    (OUTPUT / 'provenance.json').write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + '\n')
    print('Built Edinburgh tables, agreement data, figure, and provenance.')


if __name__ == '__main__':
    main()
