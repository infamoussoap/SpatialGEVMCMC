"""Scientific figures for the four saved-draw follow-up experiments."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

from paths import laplace_case, mcmc_case

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from mcmc_vs_laplace.plots import coastlines, station_draws

BASE = Path(__file__).resolve().parent
FIGURES = BASE / 'figures'
MCMC = mcmc_case
LAPLACE = laplace_case
COLORS = ('#2166ac', '#d6604d', '#328e71')
LABELS = {'mu': 'Location μ', 'eta': 'Log scale η',
          'z10': '10-year level', 'z100': '100-year level'}


def save(fig, name):
    fig.savefig(FIGURES / f'{name}.png', dpi=240, bbox_inches='tight')
    plt.close(fig)


def selected():
    values = json.loads((BASE / 'selected_stations.json').read_text())
    return values['stations']


def geometry_figures():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), layout='constrained')
    for axis, info in zip(axes.flat, selected()):
        table = pd.read_csv(BASE / info['dataset'] / 'conditional_sd.csv')
        table = table.loc[table.station == info['station']]
        units = 'mm' if info['dataset'] == 'UK' else 'cm'
        for method, color in zip(('MCMC', 'Laplace'), COLORS):
            subset = table.loc[table.method == method].sort_values('bin')
            axis.plot(subset.bin, subset.conditional_mu_sd, 'o-',
                      color=color, label=method, markersize=4)
        axis.set(title=f'{info["station_name"]} (n={info["n_observations"]})',
                 xlabel='MCMC-defined η quartile bin',
                 ylabel=f'Conditional SD of μ ({units})',
                 xticks=[1, 2, 3, 4])
        axis.set_ylim(bottom=0)
    axes[0, 0].legend()
    save(fig, 'figure_1A_conditional_uncertainty')

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout='constrained')
    for axis, dataset in zip(axes, ('UK', 'Canada')):
        table = pd.read_csv(BASE / dataset / 'geometry.csv')
        im = axis.scatter(table.funnel_mcmc, table.funnel_laplace,
                          c=table.n_observations, cmap='viridis', s=10,
                          alpha=.7, norm=Normalize(1, 30), linewidths=0)
        maximum = max(table.funnel_mcmc.max(), table.funnel_laplace.max())
        axis.plot([.9, maximum], [.9, maximum], '--', color='.4', lw=1)
        axis.set(xlabel='MCMC funnel strength F',
                 ylabel='Laplace funnel strength Fᴸ', title=dataset,
                 xlim=(.9, maximum * 1.03), ylim=(.9, maximum * 1.03))
    fig.colorbar(im, ax=axes, label='Annual observations', shrink=.8)
    save(fig, 'figure_1B_funnel_strength')

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), layout='constrained')
    tables = [pd.read_csv(BASE / d / 'geometry.csv') for d in ('UK', 'Canada')]
    norm = Normalize(0, max(np.log(t.funnel_mcmc).max() for t in tables))
    for axis, dataset, table in zip(axes, ('UK', 'Canada'), tables):
        im = axis.scatter(table.easting_km, table.northing_km, s=7,
                          c=np.log(table.funnel_mcmc), norm=norm,
                          cmap='viridis', linewidths=0)
        bad = table.loc[table.sd_ratio < .9]
        axis.scatter(bad.easting_km, bad.northing_km, s=23,
                     facecolors='none', edgecolors='black', linewidths=.6,
                     label='μ SD ratio <0.90')
        coastlines(axis, dataset)
        axis.set_title(dataset)
        axis.legend(loc='lower left', fontsize=6.5)
    fig.colorbar(im, ax=axes, label='log(MCMC funnel strength)', shrink=.7)
    save(fig, 'figure_1C_funnel_map')


def interval_figures():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout='constrained')
    tables = {}
    for axis, dataset in zip(axes, ('UK', 'Canada')):
        tables[dataset] = pd.read_csv(BASE / dataset / 'intervals.csv')
        for quantity, color in zip(('mu', 'eta', 'z100'), COLORS):
            values = tables[dataset].loc[
                tables[dataset].quantity == quantity, 'content'].sort_values()
            axis.step(values, np.arange(1, len(values) + 1) / len(values),
                      where='post', color=color, label=LABELS[quantity])
        axis.axvline(.95, color='.3', ls='--', lw=1)
        axis.axvline(.90, color='.5', ls=':', lw=1)
        axis.set(title=dataset, xlabel='MCMC content of Laplace 95% interval',
                 ylabel='Fraction of stations', ylim=(0, 1), xlim=(.77, .98))
    axes[0].legend(loc='upper left')
    save(fig, 'figure_2A_interval_content')

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), layout='constrained')
    norm = Normalize(0, max(t.loc[t.quantity == 'z100',
                                  'upper_probability'].max()
                            for t in tables.values()))
    for axis, dataset in zip(axes, ('UK', 'Canada')):
        table = tables[dataset].query('quantity == "z100"')
        im = axis.scatter(table.easting_km, table.northing_km,
                          c=table.upper_probability, norm=norm,
                          cmap='magma', s=8, linewidths=0)
        coastlines(axis, dataset)
        axis.set_title(f'{dataset}: nominal upper probability 2.5%')
    fig.colorbar(im, ax=axes, label='MCMC probability above Laplace q97.5',
                 shrink=.7)
    save(fig, 'figure_2B_return_tail_map')

    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), layout='constrained')
    p = np.linspace(.5, .995, 100)
    for axis, info in zip(axes.flat, selected()):
        dataset, station = info['dataset'], info['station']
        m = np.load(BASE / dataset / 'mcmc_z100.npy', mmap_mode='r')[
            ..., station]
        lap = np.load(BASE / dataset / 'laplace_z100.npy', mmap_mode='r')[
            ..., station].ravel()
        q_m, q_l = np.quantile(m, p), np.quantile(lap, p)
        leave_one = np.array([np.quantile(np.delete(m, c, axis=0), p)
                              for c in range(5)])
        se_m = np.sqrt(.8 * np.sum((leave_one - leave_one.mean(0)) ** 2, 0))
        shift = np.sqrt(p * (1 - p) / len(lap))
        se_l = (np.quantile(lap, p + shift)
                - np.quantile(lap, p - shift)) / 2
        ratio = q_l / q_m
        se_ratio = ratio * np.sqrt((se_l / q_l) ** 2 + (se_m / q_m) ** 2)
        axis.plot(p, ratio, color=COLORS[0])
        axis.fill_between(p, ratio - 2.776 * se_ratio,
                          ratio + 2.776 * se_ratio, color=COLORS[0], alpha=.15)
        axis.axhline(1, color='.4', ls='--', lw=1)
        axis.set(title=info['station_name'], xlabel='Posterior quantile p',
                 ylabel='Laplace / MCMC z100 quantile', xlim=(.5, .995))
        rows.extend(dict(dataset=dataset, station=station, p=level,
                         mcmc_quantile=a, laplace_quantile=b, ratio=r,
                         mcmc_chain_jackknife_mcse=em,
                         laplace_quantile_mcse=el, ratio_mcse=er)
                    for level, a, b, r, em, el, er in zip(
                        p, q_m, q_l, ratio, se_m, se_l, se_ratio))
    pd.DataFrame(rows).to_csv(BASE / 'selected_quantile_curves.csv',
                              index=False)
    save(fig, 'figure_2C_return_quantile_ratios')


def prediction_figures():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout='constrained')
    for axis, dataset in zip(axes, ('UK', 'Canada')):
        table = pd.read_csv(BASE / dataset / 'predictors.csv')
        im = axis.scatter(table.laplace_eta_sd, table.sd_ratio,
                          c=table.n_observations, cmap='viridis', s=9,
                          norm=Normalize(1, 30), alpha=.65, linewidths=0)
        axis.axhline(.9, color='.4', ls=':', lw=1)
        axis.axhline(1, color='.4', ls='--', lw=1)
        axis.set(title=dataset, xlabel='Laplace SD of log scale η',
                 ylabel='Laplace / MCMC location SD', ylim=(.5, 1.1))
    fig.colorbar(im, ax=axes, label='Annual observations', shrink=.8)
    save(fig, 'figure_3A_laplace_warning')

    table = pd.read_csv(BASE / 'failure_heatmap.csv')
    categories = ('1-5', '6-15', '16-30')
    values = table.pivot(index='uncertainty_quintile',
                         columns='record_category', values='failure_percent')
    values = values.loc[range(1, 6), list(categories)]
    fig, axis = plt.subplots(figsize=(7.2, 3.5), layout='constrained')
    im = axis.imshow(values.to_numpy(), cmap='YlOrRd', aspect='auto',
                     vmin=0, vmax=table.failure_percent.max())
    for _, row in table.iterrows():
        x, y = categories.index(row.record_category), int(
            row.uncertainty_quintile) - 1
        text = (f'{row.failure_percent:.1f}% ({int(row.failures)}/'
                f'{int(row.stations)})' if row.stations else 'No stations')
        axis.text(x, y, text, ha='center', va='center', fontsize=9,
                  color='white' if row.failure_percent > 20 else 'black')
    axis.set(xticks=range(3), xticklabels=categories, yticks=range(5),
             yticklabels=['Q1 (lowest)', 'Q2', 'Q3', 'Q4', 'Q5 (highest)'],
             xlabel='Annual observations',
             ylabel='Quintile of Laplace log-scale SD',
             title='Canada: location SD underestimated by more than 10%')
    fig.colorbar(im, ax=axis, label='Failure rate (%)')
    save(fig, 'figure_3B_failure_heatmap')

    curves = pd.read_csv(BASE / 'precision_recall.csv')
    metrics = pd.read_csv(BASE / 'prediction_metrics.csv')
    metrics = metrics.query('variant == "primary" and evaluation == '
                            '"pooled_OOF"')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout='constrained')
    for axis, outcome, title in zip(axes, ('y_mu', 'y_z100'),
                                    ('Location SD failure',
                                     '100-year upper-tail failure')):
        for model, color, label in zip(
                ('A_record_only', 'B_all_four'), COLORS,
                ('Record count only', 'All four predictors')):
            subset = curves.loc[(curves.outcome == outcome)
                                 & (curves.model == model)]
            summary = metrics.loc[(metrics.outcome == outcome)
                                   & (metrics.model == model)].iloc[0]
            axis.step(subset.recall, subset.precision, where='post',
                      color=color,
                      label=f'{label}; AP={summary.average_precision:.3f}')
        axis.axhline(summary.prevalence, color='.4', ls='--', lw=1,
                     label=f'Prevalence {summary.prevalence:.1%}')
        axis.set(title=title, xlabel='Recall', ylabel='Precision',
                 xlim=(0, 1), ylim=(0, 1))
        axis.legend(loc='upper right', fontsize=6.5)
    save(fig, 'figure_3C_precision_recall')


def spatial_figures():
    for dataset in ('UK', 'Canada'):
        saved = np.load(BASE / dataset / 'regional_draws.npz')
        fig, axes = plt.subplots(4, 2, figsize=(7.2, 7.5),
                                 layout='constrained')
        units = 'mm' if dataset == 'UK' else 'cm'
        for col, kind in enumerate(('mean', 'max')):
            for r, region in enumerate(('South', 'Central', 'North',
                                        'North10')):
                axis = axes[r, col]
                arrays = [saved[f'{method}_{kind}'][..., r].ravel()
                          for method in ('mcmc', 'laplace')]
                limits = np.quantile(np.concatenate(arrays), [.002, .998])
                grid = np.linspace(*limits, 300)
                for values, color, method in zip(arrays, COLORS,
                                                  ('MCMC', 'Laplace')):
                    axis.plot(grid, gaussian_kde(values)(grid), color=color,
                              label=method)
                if dataset == 'Canada' and r >= 2:
                    axis.set_facecolor('#f1f7f9')
                title = 'Station mean' if kind == 'mean' else 'Station maximum'
                axis.set(title=f'{region}: {title}', ylabel='Density',
                         xlabel=f'100-year return-level parameter ({units})')
        axes[0, 0].legend()
        save(fig, f'figure_4A_regional_{dataset}')

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout='constrained')
    for axis, dataset in zip(axes, ('UK', 'Canada')):
        table = pd.read_csv(BASE / dataset / 'regional_tails.csv')
        x = np.arange(4)
        for offset, kind, color in zip((-.18, .18), ('mean', 'max'), COLORS):
            subset = table.query('kind == @kind')
            axis.bar(x + offset, subset.mcmc_upper_probability, width=.34,
                     color=color, label='Regional ' + kind,
                     yerr=2.776 * subset.mcmc_mcse,
                     error_kw=dict(lw=.8, capsize=2))
        axis.axhline(.1, color='.3', ls='--', lw=1)
        axis.set(title=dataset, xticks=x,
                 xticklabels=['South', 'Central', 'North', 'North 10%'],
                 ylabel='MCMC probability above Laplace q90', ylim=(0, .95))
        axis.tick_params(axis='x', labelrotation=20)
    axes[0].legend(fontsize=7)
    save(fig, 'figure_4B_regional_upper_tail')

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout='constrained')
    for axis, dataset in zip(axes, ('UK', 'Canada')):
        table = pd.read_csv(BASE / dataset / 'spatial_pairs.csv')
        summary = pd.read_csv(BASE / dataset / 'spatial_pair_summary.csv')
        axis.scatter(table.distance_over_range, table.correlation_error,
                      s=3, alpha=.12, color=COLORS[0], linewidths=0)
        axis.fill_between(summary.distance_median, summary.error_q05,
                          summary.error_q95, color=COLORS[0], alpha=.2)
        axis.plot(summary.distance_median, summary.error_median, 'o-',
                  color=COLORS[0], markersize=3)
        axis.axhline(0, color='.4', ls='--', lw=1)
        axis.set(title=dataset, xlabel='Separation / Laplace mean μ range',
                 ylabel='Laplace - MCMC correlation of z100',
                 xscale='symlog', xlim=(0, None))
    save(fig, 'figure_4C_spatial_correlation')


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9,
                          'legend.fontsize': 7, 'axes.spines.top': False,
                          'axes.spines.right': False,
                          'font.family': 'DejaVu Sans'})
    for action in (geometry_figures, interval_figures, prediction_figures,
                   spatial_figures):
        action()
        print(action.__name__ + ' complete', flush=True)


if __name__ == '__main__':
    main()
