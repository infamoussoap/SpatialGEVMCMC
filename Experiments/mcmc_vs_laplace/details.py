"""Quantify interval content, weak-station tails, and joint discrepancies."""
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
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, skew, spearmanr

from common import field_diagnostics, file_hash, write_json
from mcmc_vs_laplace.plots import station_draws

BASE = Path(__file__).resolve().parent
MCMC = mcmc_case
LAPLACE = laplace_case


def station_metrics():
    rows, counts, worst = [], [], []
    for dataset in ('UK', 'Canada'):
        folder = BASE / dataset
        stations = pd.read_csv(ROOT / 'finalized_meshes' / dataset
                               / 'stations.csv')
        fields = pd.read_csv(folder / 'station_comparison.csv')
        returns = pd.read_csv(folder / 'return_level_comparison.csv')
        returns['field'] = 'z' + returns['return_period'].astype(str)
        values = pd.concat([fields, returns], ignore_index=True)
        values = values.join(stations[['station_name', 'n_observations']],
                             on='station')
        values['interval_width_ratio'] = (
            (values['laplace_upper_95'] - values['laplace_lower_95'])
            / (values['mcmc_upper_95'] - values['mcmc_lower_95']))
        values['relative_mean_difference'] = (
            values['laplace_mean'] / values['mcmc_mean'] - 1)
        values.insert(0, 'dataset', dataset)
        values.to_csv(folder / 'station_details.csv', index=False)
        for field in ('mu', 'logsigma', 'z10', 'z100'):
            table = values.loc[values['field'] == field]
            masks = [('all', np.ones(len(table), dtype=bool))]
            n = table['n_observations']
            masks += [('1-5', n <= 5), ('6-15', (n > 5) & (n <= 15)),
                      ('16-30', n > 15)]
            for group, mask in masks:
                data = table.loc[mask]
                row = dict(
                    dataset=dataset, field=field, record_length=group,
                    stations=len(data),
                    mean_difference=data['mean_difference'].mean()
                    if 'mean_difference' in data else float(
                        (data['laplace_mean'] - data['mcmc_mean']).mean()),
                    mean_abs_standardized_difference=float(
                        data['standardized_difference'].abs().mean()),
                    median_sd_ratio=float(data['sd_ratio'].median()),
                    min_sd_ratio=float(data['sd_ratio'].min()),
                    sd_ratio_q05=float(data['sd_ratio'].quantile(.05)),
                    sd_ratio_q95=float(data['sd_ratio'].quantile(.95)),
                    fraction_sd_below_0_9=float(
                        (data['sd_ratio'] < .9).mean()),
                    fraction_sd_below_0_8=float(
                        (data['sd_ratio'] < .8).mean()),
                    median_interval_width_ratio=float(
                        data['interval_width_ratio'].median()),
                    min_interval_width_ratio=float(
                        data['interval_width_ratio'].min()),
                    mean_mcmc_mass_in_laplace_95=float(
                        data['mcmc_mass_in_laplace_95'].mean()),
                    min_mcmc_mass_in_laplace_95=float(
                        data['mcmc_mass_in_laplace_95'].min()),
                    mass_q05=float(
                        data['mcmc_mass_in_laplace_95'].quantile(.05)),
                    fraction_mass_below_0_9=float(
                        (data['mcmc_mass_in_laplace_95'] < .9).mean()))
                rows.append(row)
            selected = pd.concat([table.nsmallest(5, 'sd_ratio'),
                                  table.loc[table['standardized_difference']
                                  .abs().nlargest(5).index]]).drop_duplicates(
                                      ['station', 'field'])
            worst.append(selected)
        n = stations['n_observations']
        counts.append(dict(
            dataset=dataset, stations=len(stations),
            observations=int(n.sum()), minimum=int(n.min()),
            median=float(n.median()), maximum=int(n.max()),
            stations_n_le_5=int((n <= 5).sum()),
            stations_n_le_15=int((n <= 15).sum()),
            stations_n_eq_30=int((n == 30).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(BASE / 'station_metric_summary.csv', index=False)
    pd.DataFrame(counts).to_csv(BASE / 'record_counts.csv', index=False)
    pd.concat(worst).to_csv(BASE / 'worst_stations.csv', index=False)
    return counts


def selected_details():
    rows, correlations, spreads = [], [], []
    selections = [('UK', 0), ('Canada', 667), ('Canada', 649)]
    for dataset, station in selections:
        info = pd.read_csv(ROOT / 'finalized_meshes' / dataset
                           / 'stations.csv').iloc[station]
        draws = [station_draws(folder, dataset, station)
                 for folder in (MCMC, LAPLACE)]
        for values in draws:
            values['sigma'] = np.exp(values['logsigma'])
        seconds = json.loads((MCMC(dataset) / 'timing.json').read_text())[
            'sampling_s']
        analytic = pd.read_csv(LAPLACE(dataset)
                               / 'station_posterior_means.csv').iloc[station]
        for field in ('mu', 'logsigma', 'sigma', 'z100'):
            a = draws[0][field]
            b = draws[1][field].ravel()
            diagnostic = field_diagnostics(a[..., None], field, seconds)
            diagnostic = diagnostic.iloc[0]
            low_a, med_a, high_a = np.quantile(a, [.025, .5, .975])
            low_b, med_b, high_b = np.quantile(b, [.025, .5, .975])
            mean_b, sd_b = b.mean(), b.std(ddof=1)
            if field in ('mu', 'logsigma'):
                mean_b, sd_b = analytic[field + '_mean'], analytic[field+'_sd']
                low_b, high_b = norm.ppf([.025, .975], loc=mean_b, scale=sd_b)
                med_b = mean_b
            content = ((a >= low_b) & (a <= high_b)).astype(float)
            content_check = field_diagnostics(content[..., None],
                                               'interval_content', seconds)
            content_check = content_check.iloc[0]
            rows.append(dict(
                dataset=dataset, station=station,
                station_name=info['station_name'],
                observations=int(info['n_observations']), field=field,
                mcmc_mean=float(a.mean()), mcmc_sd=float(a.std(ddof=1)),
                mcmc_q025=low_a, mcmc_median=med_a, mcmc_q975=high_a,
                laplace_mean=float(mean_b), laplace_sd=float(sd_b),
                laplace_q025=low_b, laplace_median=med_b,
                laplace_q975=high_b, sd_ratio=sd_b / a.std(ddof=1),
                mcmc_skew=float(skew(a.ravel(), bias=False)),
                laplace_skew=float(skew(b, bias=False)),
                mcmc_rhat=diagnostic['rhat'],
                mcmc_bulk_ess=diagnostic['ess_bulk'],
                mcmc_tail_ess=diagnostic['ess_tail'],
                mcmc_mcse=diagnostic['mcse_mean'],
                laplace_mean_mcse=0. if field in ('mu', 'logsigma')
                else float(sd_b / np.sqrt(len(b))),
                mcmc_mass_in_laplace_95=float(np.mean(
                    (a >= low_b) & (a <= high_b))),
                interval_content_mcse=content_check['mcse_mean'],
                interval_content_rhat=content_check['rhat'],
                interval_content_bulk_ess=content_check['ess_bulk'],
                mcmc_upper_tail_above_laplace_q975=float(np.mean(a > high_b)),
                diagnostic_passed=bool(diagnostic['passed'])))
        for method, values in zip(('MCMC', 'Laplace'), draws):
            a, b = values['mu'].ravel(), values['logsigma'].ravel()
            correlations.append(dict(
                dataset=dataset, station=station,
                station_name=info['station_name'], method=method,
                mu_logsigma_pearson=float(np.corrcoef(a, b)[0, 1]),
                mu_logsigma_spearman=float(spearmanr(a, b).statistic)))
            cuts = np.quantile(b, [0, .25, .5, .75, 1])
            for j in range(4):
                selected = (b >= cuts[j]) & (b <= cuts[j+1])
                spreads.append(dict(
                    dataset=dataset, station=station,
                    station_name=info['station_name'], method=method,
                    eta_quartile=j+1, eta_low=cuts[j], eta_high=cuts[j+1],
                    draws=int(selected.sum()),
                    conditional_mu_sd=float(a[selected].std(ddof=1))))
    pd.DataFrame(rows).to_csv(BASE / 'selected_details.csv', index=False)
    pd.DataFrame(correlations).to_csv(BASE / 'selected_correlations.csv',
                                       index=False)
    pd.DataFrame(spreads).to_csv(BASE / 'conditional_spread.csv', index=False)


def joint_hyperparameters():
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    labels = ['log ρμ', 'log τμ', 'log ρη', 'log τη', 'ζ']
    for row, dataset in enumerate(('UK', 'Canada')):
        case = MCMC(dataset)
        hyper = np.load(case / 'posterior/hyper_samples.npy')
        xi = np.load(case / 'posterior/xi_samples.npy')
        theta = np.concatenate([np.log(hyper),
                                np.arctanh(2 * xi)[..., None]], axis=-1)
        with np.load(LAPLACE(dataset) / 'posterior/approximation.npz') as fit:
            center = fit['theta_mean']
            covariance = fit['theta_covariance']
        residual = theta - center
        distances = np.einsum('...i,ij,...j->...', residual,
                               np.linalg.inv(covariance), residual)
        level = float(chi2.ppf(.95, 5))
        seconds = json.loads((case / 'timing.json').read_text())['sampling_s']
        probes = np.stack([distances, (distances <= level).astype(float)],
                           axis=-1)
        diagnostics = field_diagnostics(probes, 'joint_hyper', seconds)
        diagnostics.to_csv(BASE / dataset / 'joint_hyper_diagnostics.csv',
                            index=False)
        correlation = np.corrcoef(theta.reshape(-1, 5).T)
        lap_correlation = covariance / np.sqrt(np.outer(
            covariance.diagonal(), covariance.diagonal()))
        difference = lap_correlation - correlation
        axes[row, 0].imshow(difference, cmap='RdBu_r', vmin=-.15, vmax=.15)
        axes[row, 0].set(xticks=np.arange(5), yticks=np.arange(5),
                         xticklabels=labels, yticklabels=labels,
                         title=f'{dataset}: correlation difference (L - M)')
        for j in range(5):
            for k in range(5):
                axes[row, 0].text(k, j, f'{difference[j, k]:.2f}',
                                  ha='center', va='center', fontsize=8)
        grid = np.linspace(0, np.quantile(distances, .999), 300)
        axes[row, 1].hist(distances.ravel(), bins=70, density=True,
                          alpha=.55, color='#2166ac', label='MCMC')
        axes[row, 1].plot(grid, chi2.pdf(grid, 5), color='#d6604d',
                          label='Laplace: χ²(5)')
        axes[row, 1].axvline(level, color='.4', linestyle='--')
        axes[row, 1].set(xlabel='Squared Mahalanobis distance from Laplace',
                         ylabel='Density', title=f'{dataset}: joint check')
        axes[row, 1].legend(fontsize=8)
        rows.append(dict(
            dataset=dataset, nominal_probability=.95,
            mcmc_probability_in_laplace_ellipsoid=float(
                np.mean(distances <= level)),
            probability_mcse=float(diagnostics.iloc[1]['mcse_mean']),
            probability_rhat=float(diagnostics.iloc[1]['rhat']),
            max_abs_correlation_difference=float(np.max(abs(difference))),
            mahalanobis_mean=float(distances.mean()),
            nominal_mahalanobis_mean=5.))
        np.savez(BASE / dataset / 'joint_hyperparameters.npz',
                 mcmc_correlation=correlation,
                 laplace_correlation=lap_correlation,
                 squared_distances=distances)
    fig.suptitle('Low-dimensional joint posterior: location and covariance')
    fig.savefig(BASE / 'joint_hyperparameters.png', dpi=170)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(BASE / 'joint_hyper_summary.csv', index=False)


def provenance():
    hashes = {}
    for dataset in ('UK', 'Canada'):
        for parent in (MCMC, LAPLACE):
            folder = parent(dataset)
            names = ('input_audit.json', 'summary.json',
                     'posterior_fields.csv',
                     'station_posterior_means.csv', 'configuration.json',
                     'posterior/metadata.json', 'posterior/checkpoint.npz',
                     'fit_report.json', 'posterior/approximation.npz')
            for name in names:
                path = folder / name
                if path.is_file():
                    hashes[str(path.relative_to(ROOT))] = file_hash(path)
    for path in BASE.glob('*.py'):
        hashes[str(path.relative_to(ROOT))] = file_hash(path)
    for name in ('settings.json', 'common.py', 'paths.py', 'bootstrap.py'):
        hashes[name] = file_hash(ROOT / name)
    write_json(BASE / 'input_hashes.json', hashes)


if __name__ == '__main__':
    counts = station_metrics()
    selected_details()
    joint_hyperparameters()
    provenance()
    print(json.dumps(counts, indent=2), flush=True)
