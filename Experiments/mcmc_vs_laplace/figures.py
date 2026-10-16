"""Publication-size figures for the posterior comparison report."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

from paths import laplace_case, mcmc_case

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import chi2, gaussian_kde, lognorm, norm

from mcmc_vs_laplace.plots import coastlines, station_draws

BASE = Path(__file__).resolve().parent
MCMC = mcmc_case
LAPLACE = laplace_case
COLORS = ('#2166ac', '#d6604d')
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9,
                     'axes.labelsize': 8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 7})


def key_densities(dataset):
    hyper = np.load(MCMC(dataset) / 'posterior/hyper_samples.npy')
    xi = np.load(MCMC(dataset) / 'posterior/xi_samples.npy')
    with np.load(LAPLACE(dataset) / 'posterior/approximation.npz') as data:
        mean, covariance = data['theta_mean'], data['theta_covariance']
    units = 'mm' if dataset == 'UK' else 'cm'
    labels = ('ρμ (km)', f'τμ ({units})', 'ρη (km)', 'τη', 'ξ')
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.6), layout='constrained')
    for i, (axis, label) in enumerate(zip(axes.flat, labels)):
        a = hyper[..., i].ravel() if i < 4 else xi.ravel()
        sd = np.sqrt(covariance[i, i])
        low, high = np.quantile(a, [.001, .999])
        grid = np.linspace(low, high, 350)
        axis.plot(grid, gaussian_kde(a)(grid), color=COLORS[0], label='MCMC')
        if i < 4:
            density = lognorm.pdf(grid, sd, scale=np.exp(mean[i]))
        else:
            zeta = np.arctanh(2 * grid)
            density = norm.pdf(zeta, mean[i], sd) * 2 / (1 - 4 * grid**2)
        axis.plot(grid, density, color=COLORS[1], label='Laplace')
        axis.set(xlabel=label, ylabel='Density')
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),
                         loc='center', frameon=False)
    fig.savefig(BASE / dataset / 'key_densities.png', dpi=220)
    plt.close(fig)


def station_maps(dataset):
    stations = pd.read_csv(ROOT / 'finalized_meshes' / dataset
                           / 'stations.csv')
    table = pd.read_csv(BASE / dataset / 'station_comparison.csv')
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.0), layout='constrained')
    for col, field in enumerate(('mu', 'logsigma')):
        data = table.loc[table['field'] == field].sort_values('station')
        label = 'μ' if field == 'mu' else 'log σ'
        for row in range(2):
            axis = axes[row, col]
            values = (data['standardized_difference'] if row == 0
                      else data['sd_ratio'])
            if row == 0:
                limit = float(abs(values).max())
                scale = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
                title = f'{label}: mean difference / MCMC SD'
            else:
                low = .85 if dataset == 'UK' else .5
                scale = TwoSlopeNorm(vmin=low, vcenter=1, vmax=1.08)
                title = f'{label}: Laplace SD / MCMC SD'
            image = axis.scatter(stations['easting_km'],
                                  stations['northing_km'], c=values, s=3,
                                  cmap='RdBu_r', norm=scale, linewidths=0)
            coastlines(axis, dataset)
            axis.set_title(title)
            axis.set_xlabel('Easting (km)', fontsize=7)
            axis.set_ylabel('Northing (km)', fontsize=7)
            fig.colorbar(image, ax=axis, fraction=.04, pad=.02)
    fig.savefig(BASE / dataset / 'station_maps.png', dpi=240)
    plt.close(fig)


def local_densities(selections, path):
    fig, axes = plt.subplots(len(selections), 3, squeeze=False,
                             figsize=(7.1, 2.25 * len(selections)),
                             layout='constrained')
    for row, (dataset, station, name) in enumerate(selections):
        a, b = [station_draws(folder, dataset, station)
                for folder in (MCMC, LAPLACE)]
        exact = pd.read_csv(LAPLACE(dataset)
                            / 'station_posterior_means.csv').iloc[station]
        units = 'mm' if dataset == 'UK' else 'cm'
        labels = (f'μ ({units})', 'log σ', f'z100 ({units})')
        for col, (field, label) in enumerate(zip(
                ('mu', 'logsigma', 'z100'), labels)):
            axis = axes[row, col]
            first, second = a[field].ravel(), b[field].ravel()
            limits = np.quantile(np.r_[first, second], [.001, .997])
            grid = np.linspace(*limits, 350)
            axis.plot(grid, gaussian_kde(first)(grid), color=COLORS[0],
                       label='MCMC')
            density = (norm.pdf(grid, exact[field+'_mean'], exact[field+'_sd'])
                       if field != 'z100' else gaussian_kde(second)(grid))
            axis.plot(grid, density, color=COLORS[1], label='Laplace')
            axis.set(xlabel=label, ylabel='Density', title=name)
    axes[0, 0].legend(frameon=False)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def funnel_figures():
    values = [station_draws(folder, 'Canada', 667)
              for folder in (MCMC, LAPLACE)]
    xlim = np.quantile(np.r_[values[0]['mu'].ravel(),
                             values[1]['mu'].ravel()], [.001, .999])
    ylim = np.quantile(np.r_[values[0]['logsigma'].ravel(),
                             values[1]['logsigma'].ravel()], [.001, .999])
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), layout='constrained',
                             sharex=True, sharey=True)
    images = []
    for axis, data, method in zip(axes, values, ('MCMC', 'Laplace')):
        images.append(axis.hexbin(data['mu'].ravel(),
                                   data['logsigma'].ravel(), mincnt=1,
                                   gridsize=45, extent=(*xlim, *ylim),
                                   cmap='Blues'))
        axis.set(xlabel='μ (cm)', ylabel='log σ', title=method,
                  xlim=xlim, ylim=ylim)
    scale = LogNorm(vmin=1, vmax=max(image.get_array().max()
                                    for image in images))
    for image in images:
        image.set_norm(scale)
    fig.colorbar(images[0], ax=axes, fraction=.025, label='Draws per hexagon')
    fig.savefig(BASE / 'funnel.png', dpi=220)
    plt.close(fig)
    table = pd.read_csv(BASE / 'conditional_spread.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.15), layout='constrained')
    for axis, station, title in zip(axes, (667, 649),
                                     ('Stefansson Island', 'Eureka A')):
        for method, color in zip(('MCMC', 'Laplace'), COLORS):
            data = table.loc[(table['station'] == station)
                             & (table['method'] == method)]
            axis.plot(data['eta_quartile'], data['conditional_mu_sd'], 'o-',
                       color=color, label=method)
        axis.set(xticks=[1, 2, 3, 4], xlabel='Within-method log σ quartile',
                  ylabel='SD of μ within quartile (cm)', title=title)
        axis.legend(frameon=False)
    fig.savefig(BASE / 'funnel_spread.png', dpi=220)
    plt.close(fig)


def record_length():
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.4), layout='constrained')
    for row, dataset in enumerate(('UK', 'Canada')):
        table = pd.read_csv(BASE / dataset / 'station_details.csv')
        for col, field in enumerate(('mu', 'z100')):
            data = table.loc[table['field'] == field]
            axis = axes[row, col]
            axis.scatter(data['n_observations'], data['sd_ratio'], s=5,
                          alpha=.2, color=COLORS[0], linewidths=0)
            medians = data.groupby('n_observations')['sd_ratio'].median()
            axis.plot(medians.index, medians, color='.2', linewidth=1)
            axis.axhline(1, color='.4', linestyle='--', linewidth=.7)
            axis.axhline(.9, color='.6', linestyle=':', linewidth=.7)
            label = 'μ' if field == 'mu' else 'z100'
            axis.set(xlabel='Observed annual maxima',
                      ylabel='Laplace SD / MCMC SD', ylim=(.5, 1.08),
                      title=f'{dataset}: {label}')
    fig.savefig(BASE / 'record_length.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    for dataset in ('UK', 'Canada'):
        key_densities(dataset)
        station_maps(dataset)
    local_densities([('UK', 0, 'Foula (5 annual maxima)')],
                     BASE / 'UK/foula_densities.png')
    local_densities([('Canada', 667, 'Stefansson Island (3 maxima)'),
                     ('Canada', 649, 'Eureka A (3 maxima)')],
                     BASE / 'Canada/remote_densities.png')
    funnel_figures()
    record_length()
    print('Report-size figures saved.', flush=True)
