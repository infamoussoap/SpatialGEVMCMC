"""Timed Laplace fits using the configured finalized inputs and posterior."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

import numpy as np
import pandas as pd
import scipy.sparse as ss
from scipy.stats import norm

from common import (load_model, settings_for, snapshot_sources, write_json)
from JAXSpatialGEV import LaplaceGEV


def transformed_summary(fit):
    mean, covariance = fit.theta_mean, fit.theta_covariance
    names = ('rho_mu', 'tau_mu', 'rho_logsigma', 'tau_logsigma', 'xi')
    nodes, weights = np.polynomial.hermite.hermgauss(60)
    rows = []
    for i, name in enumerate(names):
        sd = np.sqrt(covariance[i, i])
        low, high = mean[i] + norm.ppf([.025, .975]) * sd
        if i < 4:
            natural_mean = np.exp(mean[i] + .5*sd**2)
            natural_sd = natural_mean*np.sqrt(np.expm1(sd**2))
            low, high = np.exp([low, high])
            median = np.exp(mean[i])
        else:
            maximum = fit.model.source.xi_config.xi_max
            values = maximum*np.tanh(mean[i] + np.sqrt(2)*sd*nodes)
            natural_mean = weights @ values / np.sqrt(np.pi)
            natural_sd = np.sqrt(weights @ values**2 / np.sqrt(np.pi)
                                  - natural_mean**2)
            low, high = maximum*np.tanh([low, high])
            median = maximum*np.tanh(mean[i])
        rows.append(dict(parameter=name, mean=float(natural_mean),
                         sd=float(natural_sd), median=float(median),
                         lower_95=float(low), upper_95=float(high)))
    return pd.DataFrame(rows)


def plot_means(case, model, means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.tri as tri

    mesh = tri.Triangulation(*model.mesh.vertices.T, model.mesh.triangles)
    figure, axes = plt.subplots(1, 2, figsize=(12, 7), layout='constrained')
    labels = (f'Location μ ({model.response_units})',
              f'Log scale (σ measured in {model.response_units})')
    for axis, values, label in zip(axes, means, labels):
        image = axis.tripcolor(mesh, values, shading='gouraud', cmap='viridis')
        dataset = case.name.split('_', 1)[0]
        geometry = json.loads((ROOT/'finalized_meshes'/dataset /
                               'design_geometry.geojson').read_text())
        for feature in geometry['features']:
            if feature['properties'].get('region') != 'land':
                continue
            geom = feature['geometry']
            polygons = ([geom['coordinates']] if geom['type'] == 'Polygon'
                        else geom['coordinates'])
            for polygon in polygons:
                for ring in polygon:
                    points = np.asarray(ring)/1000
                    axis.plot(*points.T, color='black', linewidth=.45)
        axis.set_aspect('equal')
        axis.set_xlabel('Easting (km)')
        axis.set_ylabel('Northing (km)')
        axis.set_title(label)
        figure.colorbar(image, ax=axis, fraction=.045)
    figure.suptitle(f'{case.name}: JAXSpatialGEV Laplace posterior means')
    figure.savefig(case/'posterior_means.png', dpi=170)
    plt.close(figure)


def run_case(dataset, case, draws=25000):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    case = Path(case)
    if (case/'summary.json').exists() and not args.check_inputs:
        summary = json.loads((case / 'summary.json').read_text())
        if not summary.get('complete'):
            raise RuntimeError('Incomplete SpatialGEV summary; inspect output')
        print(f'{dataset}: completed SpatialGEV fit already exists',
              flush=True)
        return
    if (case / 'posterior').exists() and not args.check_inputs:
        raise FileExistsError('Partial posterior exists; preserve it first')
    started = time.perf_counter()
    settings = settings_for(dataset)
    seed = settings['seed'] + 1729
    model, audit = load_model(dataset, settings)
    if args.check_inputs:
        if (case / 'input_audit.json').exists():
            saved = json.loads((case / 'input_audit.json').read_text())
            for key in ('model_fingerprint', 'source_csv_sha256',
                        'mesh_sha256', 'stations_sha256'):
                assert saved[key] == audit[key], key
        if (case / 'configuration.json').exists():
            saved = json.loads((case / 'configuration.json').read_text())
            assert saved['model'] == settings['model']
            assert saved['xi'] == settings['xi']
            assert saved['seed'] == seed
        print(f'{dataset}: finalized Laplace inputs and model verified; '
              f'{model.n_stations} stations; no fit run', flush=True)
        return
    case.mkdir(parents=True, exist_ok=True)
    engine = LaplaceGEV(model)
    setup_s = time.perf_counter()-started
    print(f'{dataset}: {model.n_stations} stations, {model.n_vertices} '
          f'vertices, {len(model.data.values)} maxima', flush=True)
    configuration = dict(
        dataset=dataset, method='jaxSpatialGEV', draws=draws, seed=seed,
        model=settings['model'], xi=settings['xi'], laplace=dict(
            field_tolerance=engine.field_tolerance,
            field_maxiter=engine.field_maxiter,
            marginal_tolerance=engine.marginal_tolerance,
            marginal_maxiter=engine.marginal_maxiter,
            curvature_step=engine.curvature_step))
    write_json(case/'configuration.json', configuration)
    write_json(case/'input_audit.json', audit)
    snapshot_sources(case)
    fit = engine.fit()
    fit_completed = time.perf_counter()
    write_json(case/'fit_report.json', fit.report)
    write_json(case/'optimization_history.json', engine.history)
    posterior = case/'posterior'
    posterior.mkdir(exist_ok=True)
    n = model.n_vertices
    np.savez(posterior/'approximation.npz', field_mean=fit.field_mean,
             theta_mean=fit.theta_mean, theta_covariance=fit.theta_covariance,
             sensitivity=fit.sensitivity, theta_names=fit.model.theta_names)
    ss.save_npz(posterior/'conditional_precision.npz', fit.field_factor.matrix)
    model.mesh.save(posterior/'mesh.npz')
    np.savez(posterior/'data.npz', values=model.data.values,
             station_index=model.data.station_index,
             station_xy=model.data.station_xy,
             station_ids=np.asarray(model.data.station_ids))
    means = (fit.field_mean.reshape(2, n)
             + np.asarray(model.intercepts)[:, None])
    variances = fit.field_variance().reshape(2, n)
    nodal = pd.DataFrame(dict(easting_km=model.mesh.vertices[:, 0],
                             northing_km=model.mesh.vertices[:, 1]))
    for i, name in enumerate(('mu', 'logsigma')):
        nodal[name+'_mean'] = means[i]
        nodal[name+'_sd'] = np.sqrt(variances[i])
        nodal[name+'_lower_95'] = means[i]-1.95996398454*np.sqrt(variances[i])
        nodal[name+'_upper_95'] = means[i]+1.95996398454*np.sqrt(variances[i])
    nodal.to_csv(case/'posterior_fields.csv', index=False)
    stations = pd.read_csv(ROOT/'finalized_meshes'/dataset/'stations.csv')
    station_means = fit.model.parameters(fit.field_mean, fit.theta_mean)
    station_covariance = fit.station_covariance()
    for i, name in enumerate(('mu', 'logsigma')):
        stations[name+'_mean'] = station_means[:, i]
        stations[name+'_sd'] = np.sqrt(station_covariance[:, i, i])
        stations[name+'_lower_95'] = (station_means[:, i]
                                     - 1.95996398454*stations[name+'_sd'])
        stations[name+'_upper_95'] = (station_means[:, i]
                                     + 1.95996398454*stations[name+'_sd'])
    stations['mu_logsigma_covariance'] = station_covariance[:, 0, 1]
    stations.to_csv(case/'station_posterior_means.csv', index=False)
    transformed_summary(fit).to_csv(case/'key_parameter_summary.csv',
                                    index=False)

    sampling_started = time.perf_counter()
    mu_file = np.lib.format.open_memmap(posterior/'mesh_mu.npy', mode='w+',
                                      dtype=float, shape=(1, draws, n))
    eta_file = np.lib.format.open_memmap(
        posterior/'mesh_logsigma.npy', mode='w+', dtype=float,
        shape=(1, draws, n))
    theta_file = np.empty((1, draws, 5))
    minima = np.full(model.n_stations, np.inf)
    maxima = np.full(model.n_stations, -np.inf)
    np.minimum.at(minima, model.data.station_index, model.data.values)
    np.maximum.at(maxima, model.data.station_index, model.data.values)
    invalid_draws, invalid_station_pairs, first = 0, 0, 0
    for fields, theta in fit.draw(draws=draws, seed=seed):
        stop = first+len(fields)
        mu_file[0, first:stop] = fields[:, :n]+model.intercepts[0]
        eta_file[0, first:stop] = fields[:, n:]+model.intercepts[1]
        theta_file[0, first:stop] = theta
        mu = (model.B @ fields[:, :n].T).T+model.intercepts[0]
        eta = (model.B @ fields[:, n:].T).T+model.intercepts[1]
        xi = model.xi_config.xi_max*np.tanh(theta[:, 4, None])
        extreme = np.where(xi >= 0, minima, maxima)
        support = 1+xi*(extreme-mu)*np.exp(-eta)
        invalid = (support <= 0) | ~np.isfinite(support)
        invalid_draws += int(np.any(invalid, axis=1).sum())
        invalid_station_pairs += int(invalid.sum())
        first = stop
    mu_file.flush()
    eta_file.flush()
    np.save(posterior/'theta_samples.npy', theta_file)
    np.save(posterior/'hyper_samples.npy', np.exp(theta_file[..., :4]))
    np.save(posterior/'xi_samples.npy', model.xi_config.xi_max*np.tanh(
        theta_file[..., 4]))
    sampling_s = time.perf_counter()-sampling_started
    analysis_started = time.perf_counter()
    plot_means(case, model, means)
    timing = dict(input_and_model_setup_s=setup_s, fit_s=fit.report['fit_s'],
                  setup_and_fit_s=fit_completed-started,
                  optimization_s=fit.report['optimization_s'],
                  gaussian_sampling_and_io_s=sampling_s,
                  analysis_s=time.perf_counter()-analysis_started,
                  total_wall_s=time.perf_counter()-started)
    summary = dict(complete=True, dataset=dataset, method='jaxSpatialGEV',
                   model_fingerprint=model.fingerprint, draws=draws, seed=seed,
                   stations=model.n_stations, mesh_vertices=n, timing=timing,
                   mean_estimator='analytic joint Gaussian mean',
                   invalid_observed_support_draws=invalid_draws,
                   invalid_observed_support_fraction=invalid_draws/draws,
                   invalid_station_draw_fraction=invalid_station_pairs /
                   (draws*model.n_stations), support_filtering=False,
                   fit_report=fit.report)
    write_json(case/'timing.json', timing)
    pd.DataFrame([timing]).to_csv(case/'timing.csv', index=False)
    write_json(case/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
