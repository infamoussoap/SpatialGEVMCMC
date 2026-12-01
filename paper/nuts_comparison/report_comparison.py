"""Write the comparison report and table from saved analysis summaries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'comparison'
STAT_LABELS = {'mean': 'mean', 'sd': 'SD', 'q025': '2.5% endpoint',
               'q975': '97.5% endpoint'}
GROUP_LABELS = {'hyperparameters': 'Five hyperparameters',
                'station_mu': 'Station μ', 'station_eta': 'Station η',
                'station_z100': 'Station z₁₀₀',
                'regional_network': 'Regional station network',
                'regional_spatial': 'Regional spatial functionals'}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def precision_results(differences, timings):
    """Compare actual errors and conditional matched-precision costs."""
    frame = differences.copy()
    time_ratio = timings['NUTS']['total_s'] / timings['LR-SOL']['total_s']
    frame['relative_precision_efficiency_lr_over_nuts'] = (
        time_ratio / frame.mcse_ratio_lr_over_nuts**2)
    frame.to_csv(OUTPUT / 'precision_by_estimand.csv', index=False)
    rows = []
    for (group, stat), part in frame.groupby(['group', 'statistic']):
        ratio = part.mcse_ratio_lr_over_nuts.dropna()
        efficiency = part.relative_precision_efficiency_lr_over_nuts
        rows.append(dict(group=group, statistic=stat,
            estimates=len(part),
            fraction_lr_mcse_no_larger=(ratio <= 1).mean(),
            median_mcse_ratio_lr_over_nuts=ratio.median(),
            median_precision_efficiency=efficiency.median(),
            minimum_precision_efficiency=efficiency.min(),
            maximum_precision_efficiency=efficiency.max()))
    pd.DataFrame(rows).to_csv(OUTPUT / 'precision_by_group.csv', index=False)

    # A common, explicit target: each statistic must be at least as precise
    # as the better of the two existing estimates. These projections assume
    # MCSE^2 scales as 1/n and do not establish absence of sampler bias.
    target = np.minimum(frame.lr_sol_mcse, frame.nuts_mcse)
    frame['common_target_mcse'] = target
    projected = {}
    missing = frame.loc[~frame.agreement_assessable,
                         ['group', 'parameter', 'statistic']]
    for method, column in [('LR-SOL', 'lr_sol_mcse'), ('NUTS', 'nuts_mcse')]:
        if len(missing):
            projected[method] = None
            continue
        factor = float(np.max((frame[column] / target)**2))
        timing = timings[method]
        projected_draws = int(np.ceil(timing['retained'] * factor))
        projected[method] = dict(
            retained_multiplier=factor,
            projected_draws_per_chain=projected_draws,
            projected_total_s=(timing['total_s'] - timing['sampling_s']
                               + factor * timing['sampling_s']))
    frame.to_csv(OUTPUT / 'common_precision_targets.csv', index=False)
    results = dict(
        definition='Each of 840 estimands, for its mean, SD and both 95% '
                   'interval endpoints, must have MCSE no greater than the '
                   'smaller of the two observed MCSE estimates.',
        observed_matched_precision_achieved=False,
        reliable_matched_precision_comparison_established=False,
        complete_precision_assessment=not len(missing),
        unavailable_estimates=missing.to_dict(orient='records'),
        reason=('Some MCSEs are unavailable; complete precision matching '
                'cannot be assessed.' if len(missing) else
                'Neither run meets every post-hoc common MCSE target. '
                'Sampler health and agreement are assessed separately.'),
        common_target_is_post_hoc=True,
        observed_total_runtime_ratio=time_ratio,
        projections=projected,
        projection_assumptions='Independent stationary sampling; fixed '
            'warmup/overhead and sampling rate; MCSE^2 proportional to 1/n. '
            'Does not repair bias or certify convergence. Endpoint MCSEs '
            'and maxima across many correlated estimates are noisy.',
        projection_is_not_a_measured_benchmark=True)
    write_json(OUTPUT / 'matched_precision.json', results)
    return results


def format_posterior(row):
    return (f'mean {row["mean"]:.5g}, SD {row["sd"]:.5g}, '
            f'95% interval [{row["q025"]:.5g}, {row["q975"]:.5g}]')


def add_sampling_efficiency(table, timings):
    table = table.copy()
    table['sampling_s'] = table.method.map(
        lambda method: timings[method]['sampling_s'])
    for kind in ('bulk', 'tail'):
        table[f'median_{kind}_ess'] = (
            table[f'median_{kind}_ess_per_s'] * table.runtime_s)
        column = f'median_{kind}_ess_per_sampling_s'
        table[column] = (table[f'median_{kind}_ess_per_s']
                         * table.runtime_s / table.sampling_s)
        reference = table.loc[table.method == 'NUTS', column].iloc[0]
        table[f'relative_{kind}_efficiency_sampling'] = (
            table[column] / reference)

    return table


def write_table(table):
    display = pd.DataFrame({
        'Method': table.method,
        'Runtime (s; total / sampling)': [
            f'{a:.2f} / {b:.2f}' for a, b in zip(
                table.runtime_s, table.sampling_s)],
        'Maximum R̂': table.max_rhat.map(lambda x: f'{x:.5f}'),
        'Minimum ESS (bulk / tail)': [
            f'{a:.0f} / {b:.0f}' for a, b in zip(
                table.min_bulk_ess, table.min_tail_ess)],
        'Median ESS (bulk / tail)': [
            f'{a:.0f} / {b:.0f}' for a, b in zip(
                table.median_bulk_ess, table.median_tail_ess)],
        'Median ESS/s: total (bulk / tail)': [
            f'{a:.2f} / {b:.2f}' for a, b in zip(
                table.median_bulk_ess_per_s, table.median_tail_ess_per_s)],
        'Median ESS/s: sampling only (bulk / tail)': [
            f'{a:.2f} / {b:.2f}' for a, b in zip(
                table.median_bulk_ess_per_sampling_s,
                table.median_tail_ess_per_sampling_s)],
        'Relative efficiency: total (bulk / tail)': [
            f'{a:.2f}× / {b:.2f}×' for a, b in zip(
                table.relative_bulk_efficiency,
                table.relative_tail_efficiency)],
        'Relative efficiency: sampling only (bulk / tail)': [
            f'{a:.2f}× / {b:.2f}×' for a, b in zip(
                table.relative_bulk_efficiency_sampling,
                table.relative_tail_efficiency_sampling)]})
    display.to_csv(OUTPUT / 'comparison_table_formatted.csv', index=False)
    latex = display.copy()
    latex.columns = ['Method', 'Runtime (s; total/sampling)',
                     r'Maximum $\hat R$', 'Minimum ESS (B/T)',
                     'Median ESS (B/T)',
                     'ESS/s total (B/T)', 'ESS/s sampling (B/T)',
                     'Relative total (B/T)', 'Relative sampling (B/T)']
    for column in latex.columns:
        latex[column] = latex[column].astype(str).str.replace('×', r'$\times$')
    latex.to_latex(OUTPUT / 'comparison_table.tex', index=False, escape=False)
    return display.to_html(index=False, escape=True, border=0)


def main():
    summary = pd.read_csv(OUTPUT / 'posterior_summary.csv')
    differences = pd.read_csv(OUTPUT / 'posterior_differences.csv')
    agreement = pd.read_csv(OUTPUT / 'agreement_by_group.csv')
    efficiency = pd.read_csv(OUTPUT / 'efficiency_by_group.csv')
    table = pd.read_csv(OUTPUT / 'comparison_table.csv')
    analysis = json.loads((OUTPUT / 'summary.json').read_text())
    target = json.loads((OUTPUT / 'target_validation.json').read_text())
    nuts = json.loads((HERE / 'rstan_full/summary.json').read_text())
    config = json.loads((HERE / 'rstan_full/configuration.json').read_text())
    lr_summary = json.loads((HERE / 'mcmc/summary.json').read_text())
    health = nuts['convergence']['nuts']
    table = add_sampling_efficiency(table, analysis['timings'])
    table.to_csv(OUTPUT / 'comparison_table.csv', index=False)
    analysis['table'] = table.to_dict(orient='records')
    write_json(OUTPUT / 'summary.json', analysis)

    for group in efficiency.group.unique():
        mask = efficiency.group == group
        reference = efficiency[mask & (efficiency.method == 'NUTS')]
        for kind in ('bulk', 'tail'):
            values = summary[summary.group == group].groupby('method')[
                f'ess_{kind}'].median()
            efficiency.loc[mask, f'median_{kind}_ess'] = (
                efficiency.loc[mask, 'method'].map(values))
            column = f'median_{kind}_ess_per_sampling_s'
            efficiency.loc[mask, f'relative_{kind}_efficiency_sampling'] = (
                efficiency.loc[mask, column] / reference.iloc[0][column])

    efficiency.to_csv(OUTPUT / 'efficiency_by_group.csv', index=False)
    table_html = write_table(table)
    stations = pd.read_csv(HERE / 'stations.csv')
    fields = ('src_id', 'station_name', 'historic_county',
              'latitude', 'longitude')
    for frame in (summary, differences):
        for field in fields:
            frame[field] = None
        for group in ('station_mu', 'station_eta', 'station_z100'):
            mask = frame.group == group
            ids = frame.loc[mask, 'parameter'].str.extract(
                r'\[(\d+)\]', expand=False).astype(int)
            for field in fields:
                frame.loc[mask, field] = stations[field].to_numpy()[ids]

    summary.to_csv(OUTPUT / 'posterior_summary.csv', index=False)
    differences.to_csv(OUTPUT / 'posterior_differences.csv', index=False)
    matched = precision_results(differences, analysis['timings'])
    subsets = [('hyperparameters', summary.group == 'hyperparameters'),
               ('stations', summary.group.str.startswith('station_')),
               ('regional', summary.group.str.startswith('regional_'))]
    for label, mask in subsets:
        summary[mask].to_csv(OUTPUT / (label + '_summary.csv'), index=False)

    significant = differences[differences.holm_significant_0_05]
    unavailable = int((~differences.agreement_assessable).sum())
    estimable = int(differences.agreement_assessable.sum())
    disagreeing = sorted(significant.parameter.unique())
    healthy = bool(health['sampler_diagnostics_acceptable'])
    diagnostic_ok = bool(table.all_rhat_ess_pass.all())
    count = health['divergences']
    rate = count / nuts['total_retained_draws']
    totals = differences.groupby('statistic').agg(
        comparisons=('parameter', 'size'),
        fraction_within_1_96_mcse=('within_1_96_mcse', 'mean'),
        median_mcse_ratio_lr_over_nuts=('mcse_ratio_lr_over_nuts', 'median'))
    write_json(OUTPUT / 'conclusions.json', dict(
        all_requested_rhat_ess_screens_pass=diagnostic_ok,
        nuts_divergences=count, nuts_divergence_rate=rate,
        nuts_health_check_pass=healthy,
        posterior_agreement_established=(not len(significant)
            and healthy and not unavailable),
        unavailable_mcse_comparisons=unavailable,
        significant_disagreements_after_global_holm=len(significant),
        disagreeing_parameters=disagreeing,
        summary_statistics=totals.to_dict(orient='index'),
        matched_precision_benchmark_established=False,
        observed_runtime_ratio_lr_advantage=matched[
            'observed_total_runtime_ratio'],
        comparison_table=table.to_dict(orient='records'),
        new_mcmc_sampling=False,
        interpretation='MCSE tests assess consistency, not equivalence. '
            'Divergences and resolved disagreements must be considered '
            'before interpreting computational gains.'))

    items, station_items, efficiency_items = [], [], []
    for group in ('hyperparameters', 'regional_network', 'regional_spatial'):
        for name in summary[summary.group == group].parameter.unique():
            part = summary[summary.parameter == name].set_index('method')
            z = differences[differences.parameter == name]
            z = z.set_index('statistic')
            checks = ', '.join(f'{STAT_LABELS[stat]} '
                f'{z.loc[stat, "standardized_difference"]:.2f}'
                for stat in STAT_LABELS)
            items.append(f'<li><b>{name}</b>: LR-SOL '
                f'{format_posterior(part.loc["LR-SOL"])}; NUTS '
                f'{format_posterior(part.loc["NUTS"])}. '
                f'Standardized differences: {checks}.</li>')
    for group in ('station_mu', 'station_eta', 'station_z100'):
        part = agreement[agreement.group == group].set_index('statistic')
        text = ', '.join(f'{STAT_LABELS[stat]} '
            f'{100 * part.loc[stat, "fraction_within_1_96_mcse"]:.1f}%'
            for stat in STAT_LABELS)
        station_items.append(f'<li>{GROUP_LABELS[group]}: {text} within '
                             '1.96 combined Monte Carlo SE.</li>')
    for group, label in GROUP_LABELS.items():
        part = efficiency[efficiency.group == group].set_index('method')
        a, b = part.loc['LR-SOL'], part.loc['NUTS']
        efficiency_items.append(f'<li>{label}: median bulk/tail ESS, '
            f'LR-SOL {a.median_bulk_ess:.0f}/{a.median_tail_ess:.0f}; '
            f'NUTS {b.median_bulk_ess:.0f}/{b.median_tail_ess:.0f}. '
            f'Minimum ESS, LR-SOL {a.min_bulk_ess:.0f}/'
            f'{a.min_tail_ess:.0f}; NUTS {b.min_bulk_ess:.0f}/'
            f'{b.min_tail_ess:.0f}. Median bulk/tail ESS per total '
            f'wall second, LR-SOL {a.median_bulk_ess_per_total_s:.2f}/'
            f'{a.median_tail_ess_per_total_s:.2f}; '
            f'NUTS {b.median_bulk_ess_per_total_s:.2f}/'
            f'{b.median_tail_ess_per_total_s:.2f}. '
            f'LR-SOL total-time ratios {a.relative_bulk_efficiency:.1f}x/'
            f'{a.relative_tail_efficiency:.1f}x. Sampling-only ESS/s: '
            f'LR-SOL {a.median_bulk_ess_per_sampling_s:.2f}/'
            f'{a.median_tail_ess_per_sampling_s:.2f}; '
            f'NUTS {b.median_bulk_ess_per_sampling_s:.2f}/'
            f'{b.median_tail_ess_per_sampling_s:.2f}. '
            'LR-SOL sampling-only ratios '
            f'{a.relative_bulk_efficiency_sampling:.1f}x/'
            f'{a.relative_tail_efficiency_sampling:.1f}x.</li>')

    names = ', '.join(disagreeing) if disagreeing else 'none'
    bfmi = [row['energy_bfmi'] for row in health['by_chain']
            if row['energy_bfmi'] is not None]
    bfmi_range = (f'{min(bfmi):.3f} to {max(bfmi):.3f}' if bfmi
                  else 'unavailable')
    completion_html = ''
    report_path = OUTPUT / 'report.html'
    if report_path.exists():
        existing = report_path.read_text()
        first = existing.find('<!-- completion-review:start -->')
        last = existing.find('<!-- completion-review:end -->')
        if first >= 0 and last > first:
            completion_html = existing[
                first:last + len('<!-- completion-review:end -->')]

    if config['preconditioning']['method'] == 'map_identity':
        initialization_heading = 'MAP initialization with an identity metric'
        initialization_html = '''<p>All four chains start at the
unconstrained MAP with an exact 205-by-205 identity inverse metric. No
Hessian-based preconditioning is supplied to NUTS. Ordinary dense metric
and step-size adaptation remain enabled during warmup, and the learned
metric and step size are frozen for retained sampling and continuation.
Curvature may be used to refine the MAP optimization; it is not used to
construct the initial sampler metric. Native initialization records verify
the MAP coordinates and identity metric exactly for each chain.</p>'''
    else:
        initialization_heading = 'Appendix C preconditioning'
        initialization_html = '''<p>The initialization follows
<code>nuts_from_map</code> in
<a href="https://arxiv.org/pdf/2608.05425">Appendix C of the preprint</a>:
initialize all chains at the unconstrained MAP; compute the full
log-posterior Hessian including the transformation Jacobian; symmetrize
its negative, floor precision eigenvalues at 1e-8, and supply its inverse
as Stan's initial dense inverse metric. Warmup adaptation remains enabled.
The Stan Hessian is checked independently against JAX.</p>'''

    if config.get('fixed_retained_length'):
        stopping_html = f'''<p>NUTS retains exactly
{config['initial_samples']:,} draws per chain after
{config['warmup']:,} warmup iterations. Diagnostics are reported without
extending the run. Its stopping reason is {nuts['stopping_reason']}.</p>'''
    else:
        stopping_html = f'''<p>NUTS is assessed after
{config['initial_samples']:,} retained iterations and then every
{config['extension']:,}, up to {config['maximum_samples']:,}. The diagnostic
thresholds are rank R-hat below 1.01 and both ESS values at least 400.
Its stopping reason is {nuts['stopping_reason']}.</p>'''

    body = f'''<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Edinburgh: LR-SOL versus MAP-initialized NUTS</title>
<style>
body {{font:16px/1.6 system-ui,sans-serif;color:#23313a;max-width:1120px;
       margin:40px auto;padding:0 24px}}
h1 {{font-size:27px;line-height:1.25}} h2 {{font-size:21px;margin-top:30px}}
table {{width:100%;border-collapse:collapse;font-size:14px}}
th,td {{padding:12px 8px;border-bottom:1px solid #d5dce0;text-align:right}}
th:first-child,td:first-child {{text-align:left}} th {{background:#f0f4f6}}
img {{width:100%;height:auto}} li {{margin:8px 0}} a {{color:#166783}}
.finding {{border-left:4px solid #ae603d;padding:12px 18px;background:#fcf6f1}}
.note {{color:#53636d;font-size:14px}}
</style>
<h1>Edinburgh: LR-SOL versus MAP-initialized rstan NUTS</h1>
<p>100 vertices, 205 free parameters, 277 stations, 5,493 annual maxima.
Four chains per method. NUTS used {config['warmup']:,} warmup iterations;
LR-SOL used {lr_summary['burnin_iterations']:,}. LR-SOL retained
{analysis['timings']['LR-SOL']['retained']:,} iterations per chain; NUTS
retained {nuts['retained_per_chain']:,}.</p>
{stopping_html}
<p class="finding"><b>{len(significant)} differences remain statistically
resolved after Holm adjustment across {estimable:,} estimable comparisons.</b>
Disagreeing estimands: {names}. NUTS has {count:,} post-warmup divergences
({rate:.2%}). The observed runtime ratio is
{matched['observed_total_runtime_ratio']:.2f}x; this is not a measured
benchmark at identical precision.</p>
<h2>{initialization_heading}</h2>
{initialization_html}
<p>The target acceptance is adapt_delta={config['adapt_delta']}; other controls
retain defaults;
maximum tree depth is 10. NUTS jointly updates the fully noncentered
model; LR-S-HMC combines noncentered field/shape moves with centered
hyperparameter moves at fixed physical fields. The mode's maximum score was
{nuts['preconditioning']['maximum_gradient']:.3g}; Stan and JAX gradients
agree at the MAP. The checkpointed backend matches
Stan's native service with the supplied metric and resumes exactly.</p>
<h2>Convergence and observed cost</h2>
{table_html}
<p class="note">Runtime is whole-job wall time, including MAP preparation
for NUTS, initialization, warmup, saved draws and assessments. Total-time
ESS/s divides ESS by this runtime; sampling-only ESS/s divides the same
ESS by the recorded production-sampling time. Both are shown above.
R-hat maxima and ESS minima cover all 205 sampler coordinates plus all
840 requested/regional estimands. Median ESS and median ESS/s use the same 205 free
coordinates. Relative efficiency compares LR-SOL with NUTS using the same
timing basis. Tail ESS is the minimum at 5% and 95% quantiles.</p>
<p>Sampling-only denominators are
{analysis['timings']['LR-SOL']['sampling_s']:.2f} s for LR-SOL and
{analysis['timings']['NUTS']['sampling_s']:.2f} s for NUTS. LR-SOL records
common batched production wall time across all four chains, including
production file I/O. NUTS uses the maximum cumulative production-block
time across its four parallel workers, rather than summing worker times;
it is a critical-path approximation. Its timer includes transitions,
CSV writes and native checkpoint capture, but excludes checkpoint-file
persistence, waiting between blocks and convergence assessments. These
recorded sampling timers exclude initialization and warmup; their I/O
coverage differs, so they are not identical instrumentation of all
production overhead.</p>
<p>All requested R-hat/ESS screens pass: {diagnostic_ok}. NUTS health
check passes: {healthy}. Tree-depth-limit hits:
{health['tree_depth_limit_hits']}; available BFMI range:
{bfmi_range}. Divergences are a separate concern;
see <a href="https://mc-stan.org/learn-stan/diagnostics-warnings.html"
>Stan diagnostic guidance</a>. No earlier stopping time is inferred
from unassessed prefixes.</p>
<h2>Posterior agreement</h2>
<p>Common-target checks passed at {target['probes']} probes; maximum
log-density difference after removing an additive constant was
{target['maximum_density_difference_error']:.3g}, and maximum scaled
gradient error was {target['maximum_scaled_gradient_error']:.3g}.
Data, priors, offsets, station projection and mesh covariance match.
These checks validate density evaluation, not either transition kernel.</p>
<p>Differences are (LR-SOL minus NUTS) divided by
sqrt(MCSE_LR-SOL squared + MCSE_NUTS squared). Mean errors use mean-specific
ESS; SD errors use the autocorrelation of squared deviations and the
delta method. Interval-endpoint errors use quantile-specific ESS and the
ArviZ order-statistic method. Intervals are equal-tailed 95% intervals.
The 1.96-SE screen is pointwise; global Holm adjustment allows dependence
between stations. {unavailable} of {len(differences):,} comparisons have
unavailable quantile MCSEs and are omitted from these checks. A zero
order-statistic MCSE estimate is treated as unavailable, not exact.
Non-rejection does not prove equivalence. Batch-means
crosschecks for hyperparameters are saved separately.</p>
<ul>{''.join(items[:5])}</ul>
<ul>{''.join(station_items)}</ul>
<figure><img src="posterior_agreement.png" alt="LR-SOL versus NUTS means
and SDs for mu, eta and the 100-year return level">
<figcaption class="note">One point per station, dashed identity lines,
and plus/minus 1.96 Monte Carlo SE bars for the plotted statistic.
Bars are not posterior credible intervals. Axes have equal limits.</figcaption>
</figure>
<h2>Regional return-level functionals</h2>
<p>The primary regional mean and maximum use all 277 stations, consistent
with the paper. Supplementary summaries integrate over the entire
truncated triangulation or maximize over the continuous field. Functionals
are computed per draw before posterior summarization. The spatial maximum
is at a vertex because the return-level field is convex within each
triangle. Order-6 integration was checked at order 10.</p>
<ul>{''.join(items[5:])}</ul>
{completion_html}
<h2>Efficiency and precision</h2>
<p>Each group reports bulk/tail ESS per second using both total runtime
and sampling-only time. The same saved samples and ESS estimates are
used under both definitions; only the time denominator changes.</p>
<ul>{''.join(efficiency_items)}</ul>
<p>Per-statistic comparisons use MCSE squared times total wall time; see
<a href="precision_by_group.csv">precision_by_group.csv</a>. The
<a href="matched_precision.json">matched-precision analysis</a> defines
a common target for each mean, SD and endpoint as the smaller of the two
observed MCSEs. This post-hoc target does not establish a measured
matched-precision benchmark. Conditional
projections assume MCSE squared scales as 1/n, with a fixed sampling rate;
projections are omitted when an MCSE is unavailable. They are not measured
benchmarks and cannot correct bias. A strong
computational claim requires acceptable diagnostics and posterior
agreement alongside an explicit precision requirement.</p>
<p class="note">NUTS uses four parallel one-thread processes; LR-SOL uses
the recorded two-thread setup. One-time Stan compilation is cached;
native bridge preparation is included in NUTS whole-job time.
NUTS controller time includes optimization, Hessian construction,
validation and repeated assessments; LR-SOL includes JAX initialization.
These are practical wall times, not equal-core CPU costs.</p>
<p>Download the <a href="posterior_agreement.pdf">vector figure</a>,
<a href="comparison_table.tex">LaTeX table</a>,
<a href="hyperparameters_summary.csv">hyperparameters</a>,
<a href="stations_summary.csv">station summaries</a>,
<a href="regional_summary.csv">regional summaries</a>,
<a href="posterior_differences.csv">all differences</a>, and
<a href="efficiency_by_group.csv">bulk/tail efficiency by group</a>.</p>
</html>'''
    (OUTPUT / 'report.html').write_text(body.replace('LR-SOL', 'LR-S-HMC'))
    print('Updated report from the saved NUTS results.')


if __name__ == '__main__':
    main()
