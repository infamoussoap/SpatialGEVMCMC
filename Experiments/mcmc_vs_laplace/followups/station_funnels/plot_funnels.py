"""Compare matched hexagon counts at the strongest posterior funnels."""
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

from paths import laplace_case, mcmc_case

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

from mcmc_vs_laplace.plots import station_draws

BASE = Path(__file__).resolve().parent
MCMC = mcmc_case
LAPLACE = laplace_case
GRID = (60, 42)
TITLES = ('MCMC (25,000 draws)', 'Laplace (25,000 draws)')


def file_stem(dataset, rank, name):
    clean = re.sub('[^a-z0-9]+', '_', name.lower()).strip('_')
    return f'{dataset.lower()}_{rank:02d}_{clean}'


def count_hexagons(values, extent):
    fig, axis = plt.subplots()
    collection = axis.hexbin(values['mu'].ravel(),
                              values['logsigma'].ravel(), gridsize=GRID,
                              extent=extent, mincnt=0)
    centers = collection.get_offsets().copy()
    counts = np.asarray(collection.get_array()).copy()
    plt.close(fig)
    if counts.sum() != 25000:
        raise ValueError('Some posterior draws were excluded from hexagons')
    return centers, counts


def collect_stations():
    records, selections, checks = [], [], []
    for dataset in ('UK', 'Canada'):
        table = pd.read_csv(BASE.parent / dataset / 'geometry.csv')
        top = table.sort_values(['funnel_mcmc', 'station'],
                                 ascending=[False, True]).head(5)
        for rank, (_, row) in enumerate(top.iterrows(), 1):
            station = int(row.station)
            draws = [station_draws(folder, dataset, station)
                     for folder in (MCMC, LAPLACE)]
            combined = {name: np.concatenate([a[name].ravel() for a in draws])
                        for name in ('mu', 'logsigma')}
            limits = []
            for name in ('mu', 'logsigma'):
                low, high = combined[name].min(), combined[name].max()
                padding = .025 * (high - low)
                limits.extend([low - padding, high + padding])
            extent = tuple(limits)
            binned = [count_hexagons(values, extent) for values in draws]
            if not np.array_equal(binned[0][0], binned[1][0]):
                raise ValueError('MCMC and Laplace hexagon grids differ')
            cuts = np.quantile(draws[0]['logsigma'], [.25, .5, .75])
            stem = file_stem(dataset, rank, row.station_name)
            counts = pd.DataFrame(dict(
                mu_center=binned[0][0][:, 0], eta_center=binned[0][0][:, 1],
                mcmc_count=binned[0][1].astype(int),
                laplace_count=binned[1][1].astype(int)))
            counts.to_csv(BASE / 'hexagon_counts' / f'{stem}.csv',
                           index=False)
            record = dict(dataset=dataset, rank=rank, station=station,
                          station_name=row.station_name,
                          n_observations=int(row.n_observations),
                          funnel_mcmc=row.funnel_mcmc,
                          funnel_laplace=row.funnel_laplace,
                          sd_ratio=row.sd_ratio, stem=stem,
                          mu_min=extent[0], mu_max=extent[1],
                          eta_min=extent[2], eta_max=extent[3],
                          mcmc_draws=25000, laplace_draws=25000)
            records.append(record)
            selections.append(dict(**record, draws=draws, extent=extent,
                                   cuts=cuts, binned=binned))
            checks.append(dict(dataset=dataset, station=station,
                               shared_grid=True, all_draws_counted=True,
                               mcmc_count=int(binned[0][1].sum()),
                               laplace_count=int(binned[1][1].sum()),
                               max_hexagon_count=int(max(
                                   a[1].max() for a in binned))))
    pd.DataFrame(records).to_csv(BASE / 'top_stations.csv', index=False)
    return selections, checks


def add_panels(axes, selection, norm, overview=False):
    units = 'mm' if selection['dataset'] == 'UK' else 'cm'
    for axis, values, title in zip(axes, selection['draws'], TITLES):
        image = axis.hexbin(values['mu'].ravel(), values['logsigma'].ravel(),
                            gridsize=GRID, extent=selection['extent'],
                            mincnt=0, norm=norm, cmap='viridis',
                            linewidths=0, edgecolors='none')
        for cut in selection['cuts']:
            axis.axhline(cut, color='#f5f5f5', linestyle='--',
                          linewidth=.65, alpha=.8)
        axis.set(xlim=selection['extent'][:2],
                 ylim=selection['extent'][2:], xlabel=f'Location μ ({units})',
                 ylabel='Log scale η = log σ')
        if overview:
            method = title.split(' ')[0]
            axis.set_title(f'{selection["rank"]}. '
                           f'{selection["station_name"]} | {method}',
                           fontsize=9)
        else:
            axis.set_title(title, fontsize=11)
        annotation = (f'F = {selection["funnel_mcmc"]:.3f}'
                      if title.startswith('MCMC') else
                      f'Fᴸ = {selection["funnel_laplace"]:.3f}')
        axis.text(.025, .97, annotation, transform=axis.transAxes,
                  ha='left', va='top', fontsize=8,
                  bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
    return image


def add_colorbar(fig, image, axes, maximum, **kwargs):
    bar = fig.colorbar(image, ax=axes, label='Draws per hexagon (log colors)',
                       **kwargs)
    ticks = [n for n in (1, 3, 10, 30, 100, 300, 1000, 3000)
             if n <= maximum]
    bar.locator = FixedLocator(ticks)
    bar.formatter = FuncFormatter(lambda value, position: f'{value:,.0f}')
    bar.update_ticks()
    bar.ax.minorticks_off()


def make_figures(selections, checks):
    maximum = max(item['max_hexagon_count'] for item in checks)
    norm = LogNorm(vmin=1, vmax=maximum)
    for selection in selections:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6),
                                  layout='constrained', sharex=True,
                                  sharey=True)
        image = add_panels(axes, selection, norm)
        fig.suptitle(f'{selection["dataset"]} funnel rank '
                      f'{selection["rank"]}: {selection["station_name"]}\n'
                      f'n = {selection["n_observations"]}; '
                      f'Laplace/MCMC location SD = '
                      f'{selection["sd_ratio"]:.3f}', fontsize=13)
        add_colorbar(fig, image, axes, maximum, shrink=.85, pad=.025)
        for suffix in ('png', 'svg'):
            fig.savefig(BASE / f'{selection["stem"]}.{suffix}', dpi=240)
        plt.close(fig)
    for dataset in ('UK', 'Canada'):
        subset = [s for s in selections if s['dataset'] == dataset]
        fig, axes = plt.subplots(5, 2, figsize=(9.5, 15.5),
                                  layout='constrained')
        for row, selection in enumerate(subset):
            axes[row, 1].sharex(axes[row, 0])
            axes[row, 1].sharey(axes[row, 0])
            image = add_panels(axes[row], selection, norm, overview=True)
        fig.suptitle(f'{dataset}: five strongest MCMC posterior funnels\n'
                      '25,000 draws per panel; matched hexagons within '
                      'each station; common count colors', fontsize=13)
        add_colorbar(fig, image, list(axes.flat), maximum, shrink=.55,
                      pad=.015, fraction=.025)
        for suffix in ('png', 'svg'):
            fig.savefig(BASE / f'{dataset.lower()}_top5_funnels.{suffix}',
                         dpi=240)
        plt.close(fig)
    return maximum


def main():
    (BASE / 'hexagon_counts').mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                          'axes.spines.right': False,
                          'font.family': 'DejaVu Sans'})
    selections, checks = collect_stations()
    maximum = make_figures(selections, checks)
    metadata = dict(
        selection='Five largest MCMC funnel_mcmc values in each country',
        mcmc_source={d: str(MCMC(d)) for d in ('UK', 'Canada')},
        laplace_source={d: str(LAPLACE(d)) for d in ('UK', 'Canada')},
        posterior_refitting=False, gridsize=list(GRID),
        shared_count_color_scale=[1, maximum],
        color_scale='Logarithmic mapping of raw draw counts; empty bins white',
        extent='Union of all 50,000 draws across methods plus 2.5% padding',
        reference_lines='MCMC eta quartile boundaries, identical in each pair',
        bin_area=('Matched within each station. Physical bin areas differ '
                  'between stations; colors show raw counts, not densities'),
        individual_plots=10, country_overviews=2, formats=['png', 'svg'],
        validation=checks, all_passed=True)
    (BASE / 'validation.json').write_text(json.dumps(metadata, indent=2)
                                         + '\n')
    print(pd.read_csv(BASE / 'top_stations.csv')[[
        'dataset', 'rank', 'station_name', 'funnel_mcmc',
        'funnel_laplace']].to_string(index=False), flush=True)
    print(f'Saved 10 station comparisons and 2 country overviews; '
          f'common count scale 1-{maximum}.', flush=True)


if __name__ == '__main__':
    main()
