"""Plot approximation errors and diagnostics using saved posterior draws."""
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
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm

from common import field_diagnostics, write_json
from lrsol_asis_gev import TriMesh
from lrsol_asis_gev.likelihood import return_level

BASE = Path(__file__).resolve().parent
MCMC = mcmc_case
LAPLACE = laplace_case
COLORS = ('#2166ac', '#d6604d')


def coastlines(axis, dataset):
    geometry = json.loads((ROOT / 'finalized_meshes' / dataset
                           / 'design_geometry.geojson').read_text())
    for feature in geometry['features']:
        if feature['properties'].get('region') != 'land':
            continue
        geom = feature['geometry']
        polygons = ([geom['coordinates']] if geom['type'] == 'Polygon'
                    else geom['coordinates'])
        for polygon in polygons:
            for ring in polygon:
                axis.plot(*(np.asarray(ring) / 1000).T, color='.3',
                          linewidth=.4)
    axis.set_aspect('equal')
    axis.set_xlabel('Easting (km)')
    axis.set_ylabel('Northing (km)')


def uncertainty_plots():
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout='constrained')
    metric_rows = []
    for row, dataset in enumerate(('UK', 'Canada')):
        stations = pd.read_csv(ROOT / 'finalized_meshes' / dataset
                               / 'stations.csv')
        table = pd.read_csv(BASE / dataset / 'station_comparison.csv')
        for col, field in enumerate(('mu', 'logsigma')):
            values = table.loc[table['field'] == field].sort_values('station')
            axis = axes[row, col]
            image = axis.scatter(stations['easting_km'],
                                 stations['northing_km'], s=9,
                                 c=values['sd_ratio'], cmap='RdBu_r',
                                 norm=TwoSlopeNorm(vmin=.5, vcenter=1,
                                                   vmax=1.5))
            coastlines(axis, dataset)
            axis.set_title(f'{dataset}: {field} uncertainty')
            fig.colorbar(image, ax=axis, fraction=.045,
                         label='Laplace SD / MCMC SD', extend='both')
            counts = stations['n_observations'].to_numpy()
            for label, mask in (('1-5', counts <= 5),
                                ('6-15', (counts > 5) & (counts <= 15)),
                                ('16-30', counts > 15)):
                subset = values.loc[mask]
                metric_rows.append(dict(
                    dataset=dataset, field=field, observation_count=label,
                    stations=len(subset),
                    median_sd_ratio=float(subset['sd_ratio'].median()),
                    min_sd_ratio=float(subset['sd_ratio'].min()),
                    fraction_below_0_9=float((subset['sd_ratio'] < .9).mean()),
                    mean_absolute_standardized_difference=float(
                        subset['standardized_difference'].abs().mean())))
        axis = axes[row, 2]
        values = table.loc[table['field'] == 'mu'].sort_values('station')
        counts = stations['n_observations'].to_numpy()
        axis.scatter(counts, values['sd_ratio'], s=12, alpha=.3,
                     color=COLORS[0], edgecolors='none')
        medians = pd.DataFrame(dict(count=counts,
                                    ratio=values['sd_ratio'].to_numpy()))
        medians = medians.groupby('count')['ratio'].median()
        axis.plot(medians.index, medians, color='black', linewidth=1.5,
                  label='Median at each record length')
        axis.axhline(1, color='.5', linestyle='--')
        axis.axhline(.9, color='.7', linestyle=':')
        axis.set(xlabel='Observed annual maxima at station',
                 ylabel='Laplace SD / MCMC SD for μ',
                 title=f'{dataset}: record length and uncertainty')
        axis.set_ylim(.45, 1.2)
        axis.legend(fontsize=9)
    fig.suptitle('Spatial uncertainty: agreement can hide local failures')
    fig.savefig(BASE / 'uncertainty_comparison.png', dpi=170)
    plt.close(fig)
    pd.DataFrame(metric_rows).to_csv(BASE / 'record_length_comparison.csv',
                                     index=False)


def station_draws(folder, dataset, station):
    """Interpolate joint draws from a dataset-to-case path function."""
    mesh = TriMesh.load(ROOT / 'finalized_meshes' / dataset / 'mesh.npz')
    stations = pd.read_csv(ROOT / 'finalized_meshes' / dataset
                           / 'stations.csv')
    xy = stations.loc[[station], ['easting_km', 'northing_km']].to_numpy()
    interpolation = mesh.interpolation(xy)
    ids, weights = interpolation.vertices[0], interpolation.weights[0]
    arrays = [np.load(folder(dataset) / 'posterior' / f'mesh_{name}.npy',
                       mmap_mode='r') for name in ('mu', 'logsigma')]
    mu, eta = [np.sum(array[..., ids] * weights, axis=-1) for array in arrays]
    xi = np.load(folder(dataset) / 'posterior/xi_samples.npy')
    return dict(mu=mu, logsigma=eta, z100=return_level(mu, eta, xi, 100))


def selected_stations():
    uk = pd.read_csv(ROOT / 'finalized_meshes/UK/stations.csv')
    candidates = uk.index[uk['station_name'].str.contains('FOULA', case=False)]
    if len(candidates) != 1:
        raise ValueError('Expected one Foula station')
    selections = [('UK', int(candidates[0])), ('Canada', 667), ('Canada', 649)]
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), layout='constrained')
    rows = []
    for row, (dataset, station) in enumerate(selections):
        stations = pd.read_csv(ROOT / 'finalized_meshes' / dataset
                               / 'stations.csv')
        info = stations.iloc[station]
        a, b = [station_draws(folder, dataset, station)
                for folder in (MCMC, LAPLACE)]
        exact = pd.read_csv(LAPLACE(dataset) / 'station_posterior_means.csv')
        seconds = json.loads((MCMC(dataset) / 'timing.json').read_text())[
            'sampling_s']
        for col, field in enumerate(('mu', 'logsigma', 'z100')):
            values = a[field]
            diagnostics = field_diagnostics(values[..., None], field,
                                              seconds).iloc[0]
            lower, upper = np.quantile(values, [.025, .975])
            lap = b[field].ravel()
            mean_b, sd_b = lap.mean(), lap.std(ddof=1)
            low_b, high_b = np.quantile(lap, [.025, .975])
            if field != 'z100':
                mean_b = exact.iloc[station][field + '_mean']
                sd_b = exact.iloc[station][field + '_sd']
                low_b, high_b = norm.ppf([.025, .975], mean_b, sd_b)
            rows.append(dict(
                dataset=dataset, station=station,
                station_name=info['station_name'], field=field,
                n_observations=int(info['n_observations']),
                mcmc_mean=values.mean(), mcmc_sd=values.std(ddof=1),
                mcmc_lower_95=lower, mcmc_upper_95=upper,
                laplace_mean=mean_b, laplace_sd=sd_b,
                laplace_lower_95=low_b, laplace_upper_95=high_b,
                mcmc_rhat=diagnostics['rhat'],
                mcmc_ess_bulk=diagnostics['ess_bulk'],
                mcmc_ess_tail=diagnostics['ess_tail'],
                mcmc_mcse=diagnostics['mcse_mean'],
                mcmc_screen_passed=bool(diagnostics['passed']),
                sd_ratio=sd_b / values.std(ddof=1)))
            axis = axes[row, col]
            limits = np.quantile(np.concatenate((values.ravel(), lap)),
                                  [.001, .997])
            grid = np.linspace(*limits, 400)
            axis.plot(grid, gaussian_kde(values.ravel())(grid),
                      color=COLORS[0], label='LR-SOL ASIS MCMC')
            density = (norm.pdf(grid, mean_b, sd_b) if field != 'z100'
                       else gaussian_kde(lap)(grid))
            axis.plot(grid, density, color=COLORS[1], label='JAXSpatialGEV')
            axis.axvline(values.mean(), color=COLORS[0], linestyle=':',
                         alpha=.8)
            axis.axvline(mean_b, color=COLORS[1], linestyle=':', alpha=.8)
            label = {'mu': 'Location μ', 'logsigma': 'Log scale',
                     'z100': '100-year return level'}[field]
            units = 'mm' if dataset == 'UK' else 'cm'
            if field != 'logsigma':
                label += f' ({units})'
            axis.set(xlabel=label, ylabel='Posterior density')
            axis.set_title(f'{info["station_name"]}\n'
                           f'n={info["n_observations"]}; '
                           f'R-hat={diagnostics["rhat"]:.4f}; '
                           f'bulk ESS={diagnostics["ess_bulk"]:.0f}',
                           fontsize=10)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle('Weakly observed stations: posterior shape and tail risk\n'
                 'Dotted lines show posterior means; curves use all draws')
    fig.savefig(BASE / 'selected_station_posteriors.png', dpi=170)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(BASE / 'selected_station_diagnostics.csv',
                              index=False)


def joint_posterior():
    values = [station_draws(folder, 'Canada', 667) for folder in
              (MCMC, LAPLACE)]
    limits = [np.quantile(np.concatenate([a[name].ravel() for a in values]),
                          [.001, .999]) for name in ('mu', 'logsigma')]
    extent = (*limits[0], *limits[1])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained',
                             sharex=True, sharey=True)
    for axis, data, title in zip(axes, values,
                                 ('LR-SOL ASIS MCMC', 'JAXSpatialGEV')):
        axis.hexbin(data['mu'].ravel(), data['logsigma'].ravel(),
                    gridsize=65, extent=extent, mincnt=1, bins='log',
                    cmap='Blues')
        axis.set(xlabel='Location μ (cm)', ylabel='Log scale', title=title,
                 xlim=limits[0], ylim=limits[1])
    fig.suptitle('Stefansson Island: joint location and log-scale posterior\n'
                 'All draws; darker hexagons have greater density')
    fig.savefig(BASE / 'Canada/stefansson_joint_posterior.png', dpi=170)
    plt.close(fig)



def main():
    uncertainty_plots()
    selected_stations()
    joint_posterior()


if __name__ == '__main__':
    main()
