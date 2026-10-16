"""Compare blocked_asis and Laplace posterior moments and distributions."""
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from common import write_json
from lrsol_asis_gev import TriMesh
from lrsol_asis_gev.likelihood import return_level

BASE = Path(__file__).resolve().parent


def distribution_metrics(mean, sd, laplace_mean, laplace_sd):
    standardized = (laplace_mean-mean)/sd
    ratios = laplace_sd/sd
    return dict(
        coordinates=len(mean), mean_absolute_difference=float(np.mean(
            abs(laplace_mean-mean))), rmse=float(np.sqrt(np.mean(
                (laplace_mean-mean)**2))),
        mean_absolute_standardized_difference=
        float(np.mean(abs(standardized))),
        max_absolute_standardized_difference=float(np.max(abs(standardized))),
        median_sd_ratio=float(np.median(ratios)),
        sd_ratio_5_percent=float(np.quantile(ratios, .05)),
        sd_ratio_95_percent=float(np.quantile(ratios, .95)))


def plot_comparison(folder, mesh, mcmc, laplace):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.tri as tri

    triangulation = tri.Triangulation(*mesh.vertices.T, mesh.triangles)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), layout='constrained')
    for row, name in enumerate(('mu', 'logsigma')):
        a, b = mcmc[name+'_mean'], laplace[name+'_mean']
        low, high = min(a.min(), b.min()), max(a.max(), b.max())
        difference = b-a
        limit = float(np.max(abs(difference)))
        for col, (values, title) in enumerate(zip(
                (a, b, difference), ('LR-SOL ASIS MCMC', 'Laplace',
                                     'Laplace minus MCMC'))):
            axis = axes[row, col]
            options = dict(cmap='viridis', vmin=low, vmax=high)
            if col == 2:
                options = dict(cmap='RdBu_r', vmin=-limit, vmax=limit)
            image = axis.tripcolor(triangulation, values, shading='gouraud',
                                   **options)
            geometry = json.loads((ROOT/'finalized_meshes'/folder.name /
                                   'design_geometry.geojson').read_text())
            for feature in geometry['features']:
                if feature['properties'].get('region') != 'land':
                    continue
                geom = feature['geometry']
                polygons = ([geom['coordinates']]
                            if geom['type'] == 'Polygon'
                            else geom['coordinates'])
                for polygon in polygons:
                    for ring in polygon:
                        points = np.asarray(ring)/1000
                        axis.plot(*points.T, color='black', linewidth=.4)
            axis.set_aspect('equal')
            axis.set_xlabel('Easting (km)')
            axis.set_ylabel('Northing (km)')
            axis.set_title(f'{name}: {title}')
            fig.colorbar(image, ax=axis, fraction=.045)
    fig.suptitle(f'{folder.name}: posterior mean comparison')
    fig.savefig(folder/'posterior_mean_comparison.png', dpi=160)
    plt.close(fig)


def compare_dataset(dataset):
    started = time.perf_counter()
    folder = BASE/dataset
    folder.mkdir(exist_ok=True)
    mcmc_case = ROOT / f'{dataset}_MCMC'
    laplace_case = ROOT / f'{dataset}_SpatialGEV'
    metadata = json.loads((mcmc_case/'posterior/metadata.json').read_text())
    laplace_summary = json.loads((laplace_case/'summary.json').read_text())
    assert metadata['complete'] and laplace_summary['complete']
    assert (metadata['model_fingerprint']
            == laplace_summary['model_fingerprint'])
    mcmc_audit = json.loads((mcmc_case/'input_audit.json').read_text())
    laplace_audit = json.loads((laplace_case/'input_audit.json').read_text())
    for name in ('source_csv_sha256', 'mesh_sha256', 'stations_sha256'):
        assert mcmc_audit[name] == laplace_audit[name]
    mesh = TriMesh.load(ROOT/'finalized_meshes'/dataset/'mesh.npz')
    mcmc = pd.read_csv(mcmc_case/'posterior_fields.csv')
    laplace = pd.read_csv(laplace_case/'posterior_fields.csv')
    diagnostics = pd.read_csv(mcmc_case/'field_diagnostics.csv')
    assert len(mcmc) == len(laplace) == mesh.n_vertices
    assert np.array_equal(mcmc[['easting_km', 'northing_km']],
                           laplace[['easting_km', 'northing_km']])
    arrays_m = [np.load(mcmc_case/'posterior'/f'mesh_{name}.npy',
                       mmap_mode='r')
                for name in ('mu', 'logsigma')]
    arrays_l = [np.load(laplace_case/'posterior'/f'mesh_{name}.npy',
                       mmap_mode='r')
                for name in ('mu', 'logsigma')]
    fields, field_metrics = [], {}
    for name in ('mu', 'logsigma'):
        d = diagnostics.loc[diagnostics['parameter'].str.startswith(name+'[')]
        a, b = mcmc[name+'_mean'].to_numpy(), laplace[name+'_mean'].to_numpy()
        sd_a = mcmc[name+'_sd'].to_numpy()
        sd_b = laplace[name+'_sd'].to_numpy()
        assert np.isfinite([a, b, sd_a, sd_b]).all()
        assert min(sd_a.min(), sd_b.min()) > 0
        table = pd.DataFrame(dict(vertex=np.arange(mesh.n_vertices),
                                  field=name, mcmc_mean=a, laplace_mean=b,
                                  mcmc_sd=sd_a, laplace_sd=sd_b,
                                  mean_difference=b-a,
                                  standardized_difference=(b-a)/sd_a,
                                  sd_ratio=sd_b/sd_a,
                                  mcmc_mcse=d['mcse_mean'].to_numpy(),
                                  mcmc_rhat=d['rhat'].to_numpy(),
                                  mcmc_screen_passed=d['passed'].to_numpy()))
        table['difference_over_mcmc_mcse'] = (
            table['mean_difference']/table['mcmc_mcse'])
        fields.append(table)
        field_metrics[name] = distribution_metrics(a, sd_a, b, sd_b)
        field_metrics[name]['mcmc_failed_screens'] = int((~d['passed']).sum())
    pd.concat(fields, ignore_index=True).to_csv(folder/'field_comparison.csv',
                                               index=False)

    hyper_m = np.load(mcmc_case/'posterior/hyper_samples.npy').reshape(-1, 4)
    hyper_l = np.load(laplace_case/'posterior/hyper_samples.npy')
    hyper_l = hyper_l.reshape(-1, 4)
    xi_m = np.load(mcmc_case/'posterior/xi_samples.npy').ravel()
    xi_l = np.load(laplace_case/'posterior/xi_samples.npy').ravel()
    key_diagnostics = pd.read_csv(mcmc_case/'key_parameter_diagnostics.csv')
    key_analytic = pd.read_csv(laplace_case/'key_parameter_summary.csv')
    keys = []
    names = ('rho_mu', 'tau_mu', 'rho_logsigma', 'tau_logsigma', 'xi')
    for i, name in enumerate(names):
        a, b = (hyper_m[:, i], hyper_l[:, i]) if i < 4 else (xi_m, xi_l)
        d = key_diagnostics.loc[key_diagnostics['parameter'] == name].iloc[0]
        approx = key_analytic.loc[key_analytic['parameter'] == name].iloc[0]
        low_a, high_a = np.quantile(a, [.025, .975])
        keys.append(dict(
            parameter=name, mcmc_mean=float(a.mean()), mcmc_sd=float(a.std(
                ddof=1)), mcmc_lower_95=float(low_a),
            mcmc_upper_95=float(high_a),
            laplace_mean=float(approx['mean']), laplace_sd=float(approx['sd']),
            laplace_lower_95=float(approx['lower_95']),
            laplace_upper_95=float(approx['upper_95']),
            standardized_mean_difference=float((approx['mean']-a.mean()) /
                                                a.std(ddof=1)),
            sd_ratio=float(approx['sd']/a.std(ddof=1)),
            standardized_wasserstein=float(wasserstein_distance(a, b) /
                                           a.std(ddof=1)),
            mcmc_mass_in_laplace_95=float(np.mean(
                (a >= approx['lower_95']) & (a <= approx['upper_95']))),
            laplace_mean_mcse=0.,
            laplace_draw_mean_mcse=float(b.std(ddof=1) / np.sqrt(len(b))),
            mcmc_rhat=float(d['rhat']), mcmc_ess_bulk=float(d['ess_bulk']),
            mcmc_mcse=float(d['mcse_mean']),
            mcmc_screen_passed=bool(d['pass'])))
    pd.DataFrame(keys).to_csv(folder/'key_parameter_comparison.csv',
                              index=False)

    stations = pd.read_csv(ROOT/'finalized_meshes'/dataset/'stations.csv')
    xy = stations[['easting_km', 'northing_km']].to_numpy()
    interpolation = mesh.interpolation(xy)
    exact_laplace = pd.read_csv(laplace_case/'station_posterior_means.csv')
    for i, name in enumerate(('mu', 'logsigma')):
        expected = interpolation.apply(laplace[name+'_mean'].to_numpy())
        assert np.max(abs(expected-exact_laplace[name+'_mean'])) < 1e-9
    station_rows, return_rows = [], []
    totals = {name: dict(a=[], sa=[], b=[], sb=[])
              for name in ('mu', 'logsigma')}
    returns = {period: dict(a=[], sa=[], b=[], sb=[]) for period in (10, 100)}
    for first in range(0, len(stations), 32):
        stop = min(first+32, len(stations))
        ids = interpolation.vertices[first:stop]
        weights = interpolation.weights[first:stop]
        values = []
        for arrays in (arrays_m, arrays_l):
            pair = [np.sum(array[..., ids]*weights, axis=-1).reshape(-1,
                            stop-first) for array in arrays]
            values.append(pair)
        for i, name in enumerate(('mu', 'logsigma')):
            a, b = values[0][i], values[1][i]
            mean_a, sd_a = a.mean(axis=0), a.std(axis=0, ddof=1)
            mean_b = exact_laplace[name+'_mean'].to_numpy()[first:stop]
            sd_b = exact_laplace[name+'_sd'].to_numpy()[first:stop]
            low_a, high_a = np.quantile(a, [.025, .975], axis=0)
            low_b = exact_laplace[name+'_lower_95'].to_numpy()[first:stop]
            high_b = exact_laplace[name+'_upper_95'].to_numpy()[first:stop]
            for j in range(stop-first):
                station_rows.append(dict(
                    station=first+j, field=name, mcmc_mean=mean_a[j],
                    laplace_mean=mean_b[j], mcmc_sd=sd_a[j],
                    laplace_sd=sd_b[j],
                    mcmc_lower_95=low_a[j], mcmc_upper_95=high_a[j],
                    laplace_lower_95=low_b[j], laplace_upper_95=high_b[j],
                    mcmc_mass_in_laplace_95=float(np.mean(
                        (a[:, j] >= low_b[j]) & (a[:, j] <= high_b[j]))),
                    standardized_difference=(mean_b[j]-mean_a[j])/sd_a[j],
                    sd_ratio=sd_b[j]/sd_a[j]))
            for key, value in zip(('a', 'sa', 'b', 'sb'),
                                  (mean_a, sd_a, mean_b, sd_b)):
                totals[name][key].extend(value)
        for period in (10, 100):
            levels = [return_level(pair[0], pair[1], xi[:, None], period)
                      for pair, xi in zip(values, (xi_m, xi_l))]
            assert all(np.isfinite(level).all() for level in levels)
            summaries = [(level.mean(axis=0), level.std(axis=0, ddof=1),
                           *np.quantile(level, [.025, .975], axis=0))
                          for level in levels]
            for j in range(stop-first):
                a, b = summaries
                return_rows.append(dict(
                    station=first+j, return_period=period,
                    mcmc_mean=a[0][j], laplace_mean=b[0][j],
                    mcmc_sd=a[1][j], laplace_sd=b[1][j],
                    mcmc_lower_95=a[2][j], mcmc_upper_95=a[3][j],
                    laplace_lower_95=b[2][j], laplace_upper_95=b[3][j],
                    mcmc_mass_in_laplace_95=float(np.mean(
                        (levels[0][:, j] >= b[2][j])
                        & (levels[0][:, j] <= b[3][j]))),
                    laplace_mean_mcse=float(b[1][j] / np.sqrt(len(levels[1]))),
                    standardized_difference=(b[0][j]-a[0][j])/a[1][j],
                    sd_ratio=b[1][j]/a[1][j]))
            for key, value in zip(('a', 'sa', 'b', 'sb'),
                                  (summaries[0][0], summaries[0][1],
                                   summaries[1][0], summaries[1][1])):
                returns[period][key].extend(value)
    pd.DataFrame(station_rows).to_csv(folder/'station_comparison.csv',
                                     index=False)
    pd.DataFrame(return_rows).to_csv(folder/'return_level_comparison.csv',
                                     index=False)
    station_metrics = {name: distribution_metrics(*[np.asarray(values[key])
                       for key in ('a', 'sa', 'b', 'sb')])
                       for name, values in totals.items()}
    return_metrics = {str(period): distribution_metrics(*[
                      np.asarray(values[key])
                      for key in ('a', 'sa', 'b', 'sb')])
                      for period, values in returns.items()}
    plot_comparison(folder, mesh, mcmc, laplace)
    timing_m = json.loads((mcmc_case/'timing.json').read_text())
    convergence = json.loads((mcmc_case/'summary.json').read_text())
    summary = dict(
        dataset=dataset, passed_integrity_checks=True,
        mcmc_chains=arrays_m[0].shape[0],
        mcmc_samples_per_chain=arrays_m[0].shape[1],
        mcmc_convergence={name: convergence[name] for name in (
            'key_parameters', 'all_sampler_parameters', 'physical_fields')},
        model_fingerprint=metadata['model_fingerprint'],
        fields=field_metrics, stations=station_metrics,
        return_levels=return_metrics, key_parameters=keys,
        mcmc_timing=timing_m, laplace_timing=laplace_summary['timing'],
        laplace_invalid_support_fraction=laplace_summary[
            'invalid_observed_support_fraction'],
        comparison_s=time.perf_counter()-started,
        interpretation='Differences quantify approximation error and MCMC '
        'uncertainty; MCMC coordinates failing diagnostics are not a '
        'converged reference. Wasserstein distances have no iid p-values.')
    write_json(folder/'comparison.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    summaries = [compare_dataset(dataset) for dataset in ('UK', 'Canada')]
    write_json(BASE/'results.json', summaries)
    lines = ['LR-SOL ASIS MCMC versus JAXSpatialGEV Laplace',
             'Identical data, meshes, likelihood, shape link, and priors.',
             'Laplace field moments are analytic; return-level moments use '
             '25000 untruncated joint Gaussian draws.',
             'All integrity checks passed. Posterior agreement is assessed '
             'numerically, not imposed as a pass criterion.', '']
    for summary in summaries:
        lines.append(summary['dataset'])
        lines.append(f'  MCMC: {summary["mcmc_chains"]} chains x '
                     f'{summary["mcmc_samples_per_chain"]} retained draws')
        for name, diagnostics in summary['mcmc_convergence'].items():
            lines.append(f'  {name}: {diagnostics["failed"]} failed; '
                         f'max R-hat={diagnostics["max_rhat"]:.5f}; '
                         f'min bulk ESS={diagnostics["min_bulk_ess"]:.1f}')
        for name, stats in summary['stations'].items():
            difference = stats['mean_absolute_standardized_difference']
            lines.append(f'  Station {name}: mean |difference|/MCMC SD = '
                         f'{difference:.4f}; '
                         f'median Laplace/MCMC SD = '
                         f'{stats["median_sd_ratio"]:.4f}')
        for key in summary['key_parameters']:
            lines.append(f'  {key["parameter"]}: MCMC '
                         f'{key["mcmc_mean"]:.5g} +/- {key["mcmc_sd"]:.4g}; '
                         f'Laplace {key["laplace_mean"]:.5g} +/- '
                         f'{key["laplace_sd"]:.4g}; MCMC screen passed = '
                         f'{key["mcmc_screen_passed"]}')
        lines.append(f'  Laplace setup + fit: '
                     f'{summary["laplace_timing"]["setup_and_fit_s"]:.3f} s')
        lines.append(f'  Gaussian draws outside observed-data support: '
                     f'{100*summary["laplace_invalid_support_fraction"]:.3f}%')
        lines.append('')
    for summary in summaries:
        failed = any(item['failed'] for item in
                     summary['mcmc_convergence'].values())
        if failed:
            lines.append(f'{summary["dataset"]} blocked_asis still has '
                         'failed convergence screens; its differences '
                         'require that qualification.')
    lines.append('Passing finite-run screens does not prove convergence.')
    (BASE/'summary.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
