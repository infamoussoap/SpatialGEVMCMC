"""Compare JAX Laplace inference with the original SpatialGEV TMB code."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR))
from bootstrap import (CONFIG, OUTPUT, ROOT, configure, file_hash,
                       numerical_sources)

configure()

import jax
import numpy as np
import scipy.linalg as la
import scipy.sparse as ss
from scipy.io import mmread, mmwrite
from scipy.stats import genextreme

from JAXSpatialGEV import LaplaceGEV
from JAXSpatialGEV.sparse import SparseFactor
from lrsol_asis_gev import (ObservationData, PCPrior, SpatialGEV, TriMesh,
                            XiConfig)
from lrsol_asis_gev.spde import assemble_fem


def save_json(path, data):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)

    path.write_text(json.dumps(data, default=convert, indent=2,
                               allow_nan=False) + '\n')


def synthetic_model(seed, size=25, blocks=30, stations=100):
    """Generate nodal Matérn fields and independent GEV block maxima.

    Parameters
    ----------
    seed : int
        Random seed for both latent fields and observations.
    size, blocks : int
        Grid side length and number of block maxima per station.
    stations : int, optional
        Number of distinct randomly selected vertices; the default is 100.

    Returns
    -------
    model : lrsol_asis_gev.SpatialGEV
        Fixed-intercept model with observations at selected mesh vertices.
    truth : dict
        Generating fields, parameters, and the observation matrix.
    """
    rng = np.random.default_rng(seed)
    axis = np.linspace(*CONFIG['domain'], size)
    mesh = TriMesh.from_grid(axis, axis)
    n = mesh.n_vertices
    vertices = (np.arange(n) if stations is None else
                np.sort(rng.choice(n, size=stations, replace=False)))
    xy = mesh.vertices[vertices]
    settings = CONFIG['model']
    options = dict(mesh=mesh, mu_prior=PCPrior(*settings['mu_prior']),
                   logsigma_prior=PCPrior(*settings['logsigma_prior']),
                   mu_intercept=settings['mu_intercept'],
                   logsigma_intercept=settings['logsigma_intercept'],
                   xi=XiConfig(settings['xi_max'],
                               settings['zeta_prior_mean'],
                               settings['zeta_prior_sd']))
    xi = settings['generating_xi']
    theta = np.r_[np.log(settings['generating_rho_tau']),
                  np.arctanh(xi / settings['xi_max'])]
    mass, G = assemble_fem(mesh)
    fields = []
    for k in range(2):
        rho, tau = np.exp(theta[2*k:2*k+2])
        kappa = np.sqrt(8.) / rho
        K = kappa**2 * ss.diags(mass) + G
        Q = (K @ ss.diags(1 / mass) @ K) / (4 * np.pi * kappa**2 * tau**2)
        if n <= 200:
            L = la.cholesky(Q.toarray(), lower=True)
            field = la.solve_triangular(L.T, rng.normal(size=n), lower=False)
        else:
            field = SparseFactor(Q).sample(rng, 1)[0]
        fields.append(field)
    fields = np.stack(fields)
    offsets = np.array([settings['mu_intercept'],
                        settings['logsigma_intercept']])
    mu, eta = fields[:, vertices] + offsets[:, None]
    y = genextreme.rvs(-xi, loc=mu[:, None], scale=np.exp(eta[:, None]),
                       size=(len(xy), blocks), random_state=rng)
    model = SpatialGEV(ObservationData.from_matrix(y, xy), **options)
    expected = ss.csr_matrix((np.ones(len(vertices)),
                              (np.arange(len(vertices)), vertices)),
                             shape=(len(vertices), n))
    if ss.linalg.norm(model.B - expected) > 1e-12:
        raise AssertionError('Native SpatialGEV requires nodal stations')
    return model, dict(mu=mu, logsigma=eta, xi=xi, theta=theta, y=y,
                       station_vertices=vertices, fields=fields)


def joint_covariance(fit, selected=None):
    if selected is None:
        conditional = la.inv(fit.field_factor.matrix.toarray())
        sensitivity = fit.sensitivity
    else:
        rhs = np.zeros((len(fit.field_mean), len(selected)))
        rhs[selected, np.arange(len(selected))] = 1.
        conditional = fit.field_factor.solve(rhs)[selected]
        sensitivity = fit.sensitivity[selected]
    cross = sensitivity @ fit.theta_covariance
    return np.block([[conditional + cross @ sensitivity.T, cross],
                     [cross.T, fit.theta_covariance]])


def maximum_error(left, right):
    return float(np.max(abs(np.asarray(left) - np.asarray(right))))


def relative_error(left, right):
    return float(la.norm(np.asarray(left) - np.asarray(right))
                 / max(la.norm(np.asarray(right)), 1e-30))


def make_engine(model):
    settings = CONFIG['inference']
    return LaplaceGEV(model, field_tolerance=settings['field_tolerance'],
                      marginal_tolerance=settings['marginal_tolerance'])


def load_saved_model(case_dir):
    inputs = json.loads((case_dir / 'inputs.json').read_text())
    with np.load(case_dir / 'synthetic_data.npz', allow_pickle=False) as data:
        mesh = TriMesh(data['vertices'], data['triangles'])
        observations = ObservationData.from_matrix(data['observations'],
                                                    data['station_xy'])
    shape = inputs['shape']
    model = SpatialGEV(observations, mesh=mesh,
                       mu_prior=PCPrior(*inputs['pc'][0]),
                       logsigma_prior=PCPrior(*inputs['pc'][1]),
                       mu_intercept=inputs['offsets'][0],
                       logsigma_intercept=inputs['offsets'][1],
                       xi=XiConfig(*shape))
    return model, inputs


def save_probe_evidence(case_dir, engine, theta, fields, records):
    centered = engine.model
    evidence = []
    for i, (t, w, record) in enumerate(zip(theta, fields, records), 1):
        prepared = centered.precisions(t)
        _, gradient, H, _ = centered.conditional_terms(w, t, prepared[0])
        filename = f'jax_field_hessian_{i}.mtx'
        mmwrite(str(case_dir / filename), H, symmetry='symmetric')
        evidence.append(dict(theta=t, joint_fields=w,
                             joint_value=centered.joint_nll(w, t, prepared),
                             joint_field_gradient=gradient,
                             field_hessian_file=filename,
                             conditional_mode=record['w'],
                             marginal_value=record['value'],
                             marginal_gradient=record['gradient']))
    save_json(case_dir / 'jax_probes.json', dict(
        probes=evidence, numerical_sources=numerical_sources(),
        evidence_kind='evaluation at saved probe settings'))


def run_comparison(seed=28, size=25, blocks=30, rscript='Rscript',
                   stations=100, output_dir=None):
    """Fit independent JAX and R/TMB references and save comparison evidence.

    Parameters
    ----------
    seed, size, blocks : int
        Synthetic data seed, grid side length, and blocks per station.
    rscript : str
        Rscript executable with TMB, Matrix, and jsonlite available.
    stations : int, optional
        Number of distinct randomly selected vertex stations.
    output_dir : pathlib.Path, optional
        Output root; default is SpatialGEVTests/results.

    Returns
    -------
    result : dict
        Numerical agreement checks and native-model differences.
    """
    started = time.perf_counter()
    output_dir = OUTPUT if output_dir is None else output_dir
    if output_dir.resolve().is_relative_to(ROOT / 'reference_results'):
        raise ValueError('Fresh fits cannot overwrite frozen references')
    case_dir = output_dir.resolve() / f'seed_{seed}'
    case_dir.mkdir(parents=True, exist_ok=True)
    print(f'Preparing seed={seed}, mesh={size}x{size}, stations={stations}, '
          f'blocks={blocks}', flush=True)
    model, truth = synthetic_model(seed, size, blocks, stations)
    data_setup_s = time.perf_counter() - started
    engine = make_engine(model)
    w0, theta0 = engine.model.initial_state()
    theta0[4] = CONFIG['inference']['initial_zeta']
    print(f'Fitting JAX: seed={seed}, vertices={model.n_vertices}, '
          f'observations={len(model.data.values)}', flush=True)
    fit = engine.fit(initial_theta=theta0)
    n = model.n_vertices
    m = model.n_stations
    station_vertices = truth['station_vertices']
    selected = np.r_[station_vertices, station_vertices + n]
    compact = n > 200
    offsets = np.asarray(model.intercepts)
    jax_cov = joint_covariance(fit, selected if compact else None)
    jax_mean = np.r_[fit.field_mean, fit.theta_mean]

    # Evaluate multiple points independent of the fitted optimum.
    perturbations = np.array(CONFIG['inference']['probe_perturbations'])
    probe_theta = theta0 + perturbations
    records = []
    for theta in probe_theta:
        record = engine.evaluate(theta)
        records.append(dict(w=record['w'], value=record['value'],
                             gradient=record['gradient']))
    probe_w = np.stack([record['w'] + .001 * np.sin(np.arange(2 * n))
                        for record in records])
    centered = engine.model
    spde = {}
    for name, matrix in (('M0', centered.mass), ('M1', centered.G),
                          ('M2', centered.G2)):
        if compact:
            spde[name] = f'{name}.mtx'
            mmwrite(str(case_dir / spde[name]), matrix, symmetry='symmetric')
        else:
            spde[name] = matrix.toarray()
    inputs = dict(seed=seed, size=size, blocks=blocks, y=model.data.values,
                  loc_ind=model.data.station_index, spde=spde,
                  B=model.B.toarray(), offsets=offsets,
                  pc=[CONFIG['model']['mu_prior'],
                      CONFIG['model']['logsigma_prior']],
                  shape=[model.xi_config.xi_max,
                         model.xi_config.zeta_prior_mean,
                         model.xi_config.zeta_prior_sd],
                  initial_w=w0, initial_theta=theta0,
                  probe_w=probe_w, probe_theta=probe_theta, compact=compact,
                  station_vertices=station_vertices)
    save_json(case_dir / 'inputs.json', inputs)
    save_probe_evidence(case_dir, engine, probe_theta, probe_w, records)
    np.savez(case_dir / 'synthetic_data.npz', observations=truth['y'],
             station_xy=model.data.station_xy, vertices=model.mesh.vertices,
             triangles=model.mesh.triangles, mu=truth['mu'],
             logsigma=truth['logsigma'], theta=truth['theta'],
             station_vertices=station_vertices, fields=truth['fields'])
    save_json(case_dir / 'jax.json', dict(mean=jax_mean, covariance=jax_cov,
                                         report=fit.report,
                                         numerical_sources=
                                         numerical_sources()))
    command = [rscript, '--vanilla', str(TEST_DIR / 'reference.R'),
               str(TEST_DIR), str(case_dir)]
    reference_started = time.perf_counter()
    with (case_dir / 'reference.log').open('w') as log:
        completed = subprocess.run(command, stdout=log,
                                    stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError((case_dir / 'reference.log').read_text())
    reference_wall_s = time.perf_counter() - reference_started
    reference = json.loads((case_dir / 'reference.json').read_text())
    aligned = reference['aligned']
    names = aligned['parameter_names']
    assert names == ['w'] * (2 * n) + ['theta'] * 5
    aligned_mean = np.r_[aligned['random'], aligned['fixed']]
    aligned_cov = np.asarray(aligned['covariance'])

    checks = dict(joint_density_max_abs=0.,
                  field_gradient_max_abs=0., field_hessian_max_abs=0.,
                  conditional_mode_max_abs=0., marginal_value_max_abs=0.,
                  marginal_gradient_max_abs=0.)
    for i, (theta, record, ref) in enumerate(zip(
            probe_theta, records, reference['probes'])):
        Q = centered.precisions(theta)[0]
        _, gradient, H, _ = centered.conditional_terms(probe_w[i], theta, Q)
        checks['joint_density_max_abs'] = max(
            checks['joint_density_max_abs'],
            abs(centered.joint_nll(probe_w[i], theta) - ref['joint_value']))
        checks['field_gradient_max_abs'] = max(
            checks['field_gradient_max_abs'],
            maximum_error(gradient, ref['joint_gradient'][:2 * n]))
        if compact:
            reference_H = mmread(case_dir / ref['field_hessian_file']).tocsr()
            difference = H - reference_H
            hessian_error = (float(np.max(abs(difference.data)))
                             if difference.nnz else 0.)
        else:
            hessian_error = maximum_error(H.toarray(), np.asarray(
                ref['joint_hessian'])[:2*n, :2*n])
        checks['field_hessian_max_abs'] = max(
            checks['field_hessian_max_abs'], hessian_error)
        checks['conditional_mode_max_abs'] = max(
            checks['conditional_mode_max_abs'],
            maximum_error(record['w'], ref['conditional_mode']))
        checks['marginal_value_max_abs'] = max(
            checks['marginal_value_max_abs'],
            abs(record['value'] - ref['marginal_value']))
        checks['marginal_gradient_max_abs'] = max(
            checks['marginal_gradient_max_abs'], maximum_error(
                record['gradient'], ref['marginal_gradient']))
    checks.update(joint_mean_max_abs=maximum_error(jax_mean, aligned_mean),
                  joint_covariance_relative=relative_error(jax_cov,
                                                           aligned_cov),
                  marginal_covariance_relative=relative_error(
                      fit.theta_covariance, aligned['marginal_covariance']),
                  station_sd_max_relative=float(np.max(abs(
                      np.sqrt(np.diag(jax_cov)[:2*m]
                              / np.diag(aligned_cov)[:2*m]) - 1))))
    tolerances = CONFIG['tolerances'].copy()
    passed = {name: value < tolerances[name]
              for name, value in checks.items()}

    native = reference['native']
    native_names = native['parameter_names']
    assert native_names == (['a'] * n + ['log_b'] * n
                            + ['s', 'log_sigma_a', 'log_kappa_a',
                               'log_sigma_b', 'log_kappa_b'])
    native_mean = np.asarray(native['random'])[selected]
    native_cov = np.asarray(native['covariance'])
    native_fixed = np.asarray(native['fixed'])
    xi, log_sigma_a, log_kappa_a, log_sigma_b, log_kappa_b = native_fixed
    nominal = np.array([np.sqrt(8) * np.exp(-log_kappa_a),
                        np.exp(log_sigma_a),
                        np.sqrt(8) * np.exp(-log_kappa_b),
                        np.exp(log_sigma_b)])
    effective = nominal.copy()
    effective[[1, 3]] *= np.sqrt(4 * np.pi) * np.exp(
        [log_kappa_a, log_kappa_b])
    jax_fields = fit.field_mean[selected] + np.repeat(offsets, m)
    covariance_ids = np.arange(2 * m) if compact else selected
    jax_sd = np.sqrt(np.diag(jax_cov)[covariance_ids])
    native_sd = np.sqrt(np.diag(native_cov)[covariance_ids])
    xi_mode = model.xi_config.xi_max * np.tanh(fit.theta_mean[4])
    native_differences = dict(
        mu_mode_max_abs=maximum_error(jax_fields[:m], native_mean[:m]),
        logsigma_mode_max_abs=maximum_error(jax_fields[m:], native_mean[m:]),
        field_mode_max_standardized=float(np.max(abs(
            jax_fields - native_mean) / jax_sd)),
        station_sd_max_relative=float(np.max(abs(native_sd / jax_sd - 1))),
        xi_mode_abs=abs(xi_mode - xi),
        jax_rho_tau=np.exp(fit.theta_mean[:4]),
        native_rho_sigma=nominal, native_rho_effective_tau=effective,
        native_shape_mode=xi, jax_shape_mode=xi_mode)
    native_tolerance = CONFIG['native_tolerances']
    native_matches = bool(
        maximum_error(jax_fields, native_mean)
        < native_tolerance['field_absolute']
        and native_differences['station_sd_max_relative']
        < native_tolerance['sd_relative']
        and native_differences['xi_mode_abs'] < native_tolerance['xi_absolute']
        and maximum_error(np.exp(fit.theta_mean[:4]), effective)
        < native_tolerance['hyper_absolute'])
    rows = []
    for k, field in enumerate(('mu', 'logsigma')):
        for j in range(m):
            i = k * m + j
            vertex_id = station_vertices[j]
            field_id = k * n + vertex_id
            rows.append(dict(field=field, station=j, truth=truth[field][j],
                             vertex=int(vertex_id),
                             jax_mode=jax_fields[i], jax_sd=jax_sd[i],
                             aligned_mode=aligned_mean[field_id] + offsets[k],
                             aligned_sd=np.sqrt(aligned_cov[
                                 covariance_ids[i], covariance_ids[i]]),
                             native_mode=native_mean[i],
                             native_sd=native_sd[i]))
    with (case_dir / 'station_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    upstream = TEST_DIR / 'vendor/SpatialGEV'
    hashes = {str(path.relative_to(ROOT)): file_hash(path) for path in (
        upstream / 'src/TMB/model_ab_spde.hpp',
        upstream / 'inst/include/SpatialGEV/utils.hpp')}
    result = dict(seed=seed, vertices=n, mesh_size=size, stations=m,
                   blocks=blocks, covariance_scope=(
                       'station_fields_and_five_parameters' if compact else
                       'all_fields_and_five_parameters'),
                   observations=len(model.data.values),
                   aligned_passed=all(passed.values()),
                   native_matches=native_matches, checks=checks,
                   tolerances=tolerances, checks_passed=passed,
                   native_differences=native_differences,
                   versions=dict(python=sys.version.split()[0],
                                 jax=jax.__version__, numpy=np.__version__,
                                 **reference['versions']),
                   upstream_sha256=hashes,
                   timings=dict(data_and_model_setup_s=data_setup_s,
                                jax_fit_s=fit.report['fit_s'],
                                reference_wall_s=reference_wall_s,
                                r_aligned_fit_s=aligned['elapsed_s'],
                                r_native_fit_s=native['elapsed_s'],
                                r_compilation_s=reference['timings'][
                                    'compilation_s']),
                   elapsed_s=time.perf_counter() - started)
    save_json(case_dir / 'comparison.json', result)
    print(json.dumps(result, default=lambda a: a.tolist(), indent=2),
          flush=True)
    assert result['aligned_passed'], 'See comparison.json for failed checks'
    return result


def write_summary(results, output=None):
    output = OUTPUT if output is None else output
    save_json(output / 'summary.json', results)
    lines = ['JAXSpatialGEV versus SpatialGEV synthetic comparison',
             '=' * 53, '',
             'The convention-aligned TMB reference must pass all checks.',
             'Native agreement is measured separately, without asserting',
             'equality between different statistical models.', '']
    for result in results:
        checks = result['checks']
        native = result['native_differences']
        lines.extend([
            f"Seed {result['seed']}: {result['vertices']} mesh vertices, "
            f"{result['observations']} observations",
            f"  Aligned checks passed: {result['aligned_passed']}",
            f"  Native model matches: {result['native_matches']}",
            '  Aligned maximum fitted-coordinate error: '
            f"{checks['joint_mean_max_abs']:.6g}",
            '  Aligned relative joint-covariance error: '
            f"{checks['joint_covariance_relative']:.6g}",
            '  Native maximum location difference: '
            f"{native['mu_mode_max_abs']:.6g}",
            '  Native maximum log-scale difference: '
            f"{native['logsigma_mode_max_abs']:.6g}",
            '  Native maximum station SD relative difference: '
            f"{native['station_sd_max_relative']:.3%}", ''])
    (output / 'summary.txt').write_text('\n'.join(lines))


def test_spatialgev_agreement():
    """Regression check against an independent TMB implementation."""
    run_comparison(seed=28)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[28])
    parser.add_argument('--size', type=int, default=25)
    parser.add_argument('--blocks', type=int, default=30)
    parser.add_argument('--stations', type=int, default=100)
    parser.add_argument('--output-dir', type=Path,
                        default=OUTPUT)
    parser.add_argument('--rscript', default='Rscript')
    parser.add_argument('--no-summary', action='store_true')
    args = parser.parse_args()
    results = [run_comparison(seed, args.size, args.blocks, args.rscript,
                              args.stations, args.output_dir)
               for seed in args.seeds]
    if not args.no_summary:
        write_summary(results, args.output_dir)
