"""Recompute saved numerical comparisons without JAX, R, or fitting."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap import CONFIG, REFERENCE, ROOT, TEST_DIR, file_hash

import numpy as np
from scipy.io import mmread


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    require(path.is_file(), f'Missing evidence: {path}')
    return json.loads(path.read_text())


def array(value, shape, name):
    result = np.asarray(value, dtype=float)
    require(result.shape == shape, f'{name}: expected shape {shape}')
    require(np.isfinite(result).all(), f'{name}: nonfinite values')
    return result


def close(left, right, name, atol=2e-9):
    a, b = np.asarray(left), np.asarray(right)
    require(a.shape == b.shape, f'{name}: shape mismatch')
    require(np.isfinite(a).all() and np.isfinite(b).all(),
            f'{name}: nonfinite values')
    require(np.allclose(a, b, rtol=1e-7, atol=atol),
            f'{name}: saved value does not match numerical evidence')


def maximum(left, right):
    return float(np.max(abs(np.asarray(left) - np.asarray(right))))


def relative(left, right):
    return float(np.linalg.norm(np.asarray(left) - np.asarray(right))
                 / max(np.linalg.norm(right), 1e-30))


def covariance(value, shape, name):
    result = array(value, shape, name)
    close(result, result.T, f'{name} symmetry')
    try:
        np.linalg.cholesky(result)
    except np.linalg.LinAlgError as error:
        message = f'{name}: covariance is not positive definite'
        raise ValueError(message) from error
    return result


def sparse_matrix(case, filename, shape):
    path = (case / filename).resolve()
    require(path.is_relative_to(case.resolve()), 'Evidence path escapes case')
    require(path.is_file(), f'Missing sparse evidence: {filename}')
    result = mmread(str(path)).tocsr()
    require(result.shape == shape, f'{filename}: wrong matrix shape')
    require(np.isfinite(result.data).all(), f'{filename}: nonfinite matrix')
    return result


def source_hashes():
    records = {}
    for package in ('JAXSpatialGEV', 'lrsol_asis_gev'):
        directory = ROOT / 'Experiments/vendor' / package
        for path in sorted(directory.glob('*.py')):
            records[str(path.relative_to(ROOT))] = file_hash(path)
    return records


def verify_upstream(recorded):
    directory = TEST_DIR / 'vendor/SpatialGEV'
    upstream = read_json(directory / 'UPSTREAM.json')
    original, bundled = {}, {}
    for relative, record in upstream['files'].items():
        path = directory / relative
        require(file_hash(path) == record['sha256'],
                f'Upstream source changed: {relative}')
        if path.suffix == '.hpp':
            original[record['original_path']] = record['sha256']
            bundled[str(path.relative_to(ROOT))] = record['sha256']
    require(recorded in (original, bundled), 'Upstream hash evidence differs')


def audit_data(case, inputs, recorded):
    n, m, blocks = CONFIG['size']**2, CONFIG['stations'], CONFIG['blocks']
    expected = (int(case.name.removeprefix('seed_')), CONFIG['size'], n,
                m, blocks, m * blocks)
    actual = tuple(recorded[k] for k in ('seed', 'mesh_size', 'vertices',
                                         'stations', 'blocks', 'observations'))
    require(actual == expected, 'Dataset configuration differs from protocol')
    require(inputs['seed'] == expected[0] and inputs['size'] == CONFIG['size']
            and inputs['blocks'] == blocks, 'Input configuration mismatch')
    with np.load(case / 'synthetic_data.npz', allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    y = array(data['observations'], (m, blocks), 'observations')
    xy = array(data['station_xy'], (m, 2), 'station coordinates')
    vertices = array(data['vertices'], (n, 2), 'mesh vertices')
    triangles = np.asarray(data['triangles'])
    require(triangles.shape == (2 * (CONFIG['size'] - 1)**2, 3),
            'Wrong number of triangles')
    require(np.issubdtype(triangles.dtype, np.integer)
            and triangles.min() >= 0 and triangles.max() < n,
            'Invalid triangle connectivity')
    ids = np.asarray(data['station_vertices'])
    require(ids.shape == (m,) and np.issubdtype(ids.dtype, np.integer),
            'Invalid station vertex indices')
    require(len(np.unique(ids)) == m and ids.min() >= 0 and ids.max() < n,
            'Station vertices must be distinct and inside the mesh')
    close(xy, vertices[ids], 'Station-to-vertex mapping', atol=1e-12)
    axis = np.linspace(*CONFIG['domain'], CONFIG['size'])
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    close(vertices, grid, 'Mesh coordinates', atol=1e-12)
    close(inputs['y'], y.ravel(), 'Packed observations')
    close(inputs['loc_ind'], np.repeat(np.arange(m), blocks), 'Station order')
    close(inputs['station_vertices'], ids, 'Input station vertices')
    B = np.zeros((m, n))
    B[np.arange(m), ids] = 1
    close(inputs['B'], B, 'Station interpolation', atol=1e-12)
    settings = CONFIG['model']
    offsets = [settings['mu_intercept'], settings['logsigma_intercept']]
    close(inputs['offsets'], offsets, 'Fixed intercepts')
    close(inputs['pc'], [settings['mu_prior'], settings['logsigma_prior']],
          'PC prior settings')
    close(inputs['shape'], [settings['xi_max'], settings['zeta_prior_mean'],
                            settings['zeta_prior_sd']], 'Shape prior')
    fields = array(data['fields'], (2, n), 'Generating fields')
    close(data['mu'], fields[0, ids] + offsets[0], 'True location')
    close(data['logsigma'], fields[1, ids] + offsets[1], 'True log scale')
    truth = np.r_[np.log(settings['generating_rho_tau']), np.arctanh(
        settings['generating_xi'] / settings['xi_max'])]
    close(data['theta'], truth, 'Generating hyperparameters')
    for name in ('M0', 'M1', 'M2'):
        sparse_matrix(case, inputs['spde'][name], (n, n))
    return data, ids


def probe_checks(case, inputs, reference):
    n = CONFIG['size']**2
    jax = read_json(case / 'jax_probes.json')
    require(jax['numerical_sources'] == source_hashes(),
            'JAX probe source hashes do not match bundled implementations')
    require(len(jax['probes']) == len(reference['probes']) == 3,
            'Expected three probe evaluations')
    theta = array(inputs['probe_theta'], (3, 5), 'Probe coordinates')
    fields = array(inputs['probe_w'], (3, 2 * n), 'Probe fields')
    initial = array(inputs['initial_theta'], (5,), 'Initial coordinates')
    close(theta, initial + CONFIG['inference']['probe_perturbations'],
          'Probe perturbations')
    names = ('joint_density_max_abs', 'field_gradient_max_abs',
             'field_hessian_max_abs', 'conditional_mode_max_abs',
             'marginal_value_max_abs', 'marginal_gradient_max_abs')
    checks = dict.fromkeys(names, 0.)
    for i, (a, b) in enumerate(zip(jax['probes'], reference['probes'])):
        close(a['theta'], theta[i], 'Probe theta')
        close(a['joint_fields'], fields[i], 'Probe joint fields')
        ga = array(a['joint_field_gradient'], (2 * n,), 'JAX field gradient')
        gb = array(b['joint_gradient'], (2 * n + 5,), 'R joint gradient')
        wa = array(a['conditional_mode'], (2 * n,), 'JAX conditional mode')
        wb = array(b['conditional_mode'], (2 * n,), 'R conditional mode')
        ha = sparse_matrix(case, a['field_hessian_file'], (2 * n, 2 * n))
        hb = sparse_matrix(case, b['field_hessian_file'], (2 * n, 2 * n))
        difference = ha - hb
        hessian_error = float(np.max(abs(difference.data))) if (
            difference.nnz) else 0.
        va = array(a['marginal_gradient'], (5,), 'JAX marginal gradient')
        vb = array(b['marginal_gradient'], (5,), 'R marginal gradient')
        values = [abs(a['joint_value'] - b['joint_value']),
                  maximum(ga, gb[:2*n]), hessian_error, maximum(wa, wb),
                  abs(a['marginal_value'] - b['marginal_value']),
                  maximum(va, vb)]
        require(np.isfinite(values).all(), 'Nonfinite probe comparison')
        for key, value in zip(names, values):
            checks[key] = max(checks[key], value)
    return checks


def verify_case(case):
    """Recompute comparison errors from one saved dataset's evidence.

    Parameters
    ----------
    case : pathlib.Path
        Directory containing one dataset's numerical evidence.

    Returns
    -------
    result : dict
        Verified metadata with independently recomputed comparison errors.
    """
    case = Path(case).resolve()
    recorded = read_json(case / 'comparison.json')
    inputs = read_json(case / 'inputs.json')
    data, ids = audit_data(case, inputs, recorded)
    verify_upstream(recorded['upstream_sha256'])
    jax = read_json(case / 'jax.json')
    reference = read_json(case / 'reference.json')
    n, m = CONFIG['size']**2, CONFIG['stations']
    dimension = 2 * m + 5
    mean = array(jax['mean'], (2 * n + 5,), 'JAX fitted mean')
    cov = covariance(jax['covariance'], (dimension, dimension), 'JAX joint')
    aligned, native = reference['aligned'], reference['native']
    require(aligned['parameter_names'] == ['w'] * (2*n) + ['theta'] * 5,
            'Aligned parameter ordering differs')
    native_names = ['a'] * n + ['log_b'] * n + [
        's', 'log_sigma_a', 'log_kappa_a', 'log_sigma_b', 'log_kappa_b']
    require(native['parameter_names'] == native_names,
            'Native parameter ordering differs')
    aligned_mean = np.r_[array(aligned['random'], (2*n,), 'R field means'),
                         array(aligned['fixed'], (5,), 'R marginal means')]
    aligned_cov = covariance(aligned['covariance'], (dimension, dimension),
                              'R aligned joint')
    marginal_cov = covariance(aligned['marginal_covariance'], (5, 5),
                               'R marginal')
    close(aligned_cov[-5:, -5:], marginal_cov, 'R covariance consistency')
    for label, fit in (('aligned', aligned), ('native', native)):
        gradient = array(fit['gradient'], (5,), f'{label} gradient')
        require(np.max(abs(gradient)) < 1e-6 and fit['positive_hessian']
                and fit['converged'], f'{label}: nonstationary or invalid fit')
    report = jax['report']
    require(np.isfinite(report['marginal_gradient_norm'])
            and report['marginal_gradient_norm'] < 2e-3,
            'JAX marginal mode is not stationary')
    for key in ('curvature_relative_step_difference',
                'fine_curvature_relative_asymmetry'):
        require(np.isfinite(report[key]) and report[key] < 2e-3,
                f'JAX curvature check failed: {key}')
    eigenvalues = array(report['marginal_precision_eigenvalues'], (5,),
                        'JAX marginal precision eigenvalues')
    require(eigenvalues.min() > 0 and report['final_regularization'] == 0,
            'JAX marginal precision is not positive and unregularized')
    require(report['conditional']['final_regularization'] == 0
            and report['conditional']['minimum_support'] > 0,
            'Invalid JAX conditional mode')
    checks = probe_checks(case, inputs, reference)
    checks.update(joint_mean_max_abs=maximum(mean, aligned_mean),
                  joint_covariance_relative=relative(cov, aligned_cov),
                  marginal_covariance_relative=relative(cov[-5:, -5:],
                                                         marginal_cov),
                  station_sd_max_relative=float(np.max(abs(np.sqrt(
                      np.diag(cov)[:2*m] / np.diag(aligned_cov)[:2*m]) - 1))))
    require(recorded['tolerances'] == CONFIG['tolerances'],
            'Acceptance tolerances differ from the published protocol')
    passed = {key: value < CONFIG['tolerances'][key]
              for key, value in checks.items()}
    require(all(passed.values()), f'Aligned comparison failed: {checks}')
    for key, value in checks.items():
        close(value, recorded['checks'][key], f'Recorded error {key}')
    require(recorded['checks_passed'] == passed and recorded['aligned_passed'],
            'Recorded aligned pass flags contradict numerical evidence')
    selected = np.r_[ids, ids + n]
    offsets = np.repeat(inputs['offsets'], m)
    station_mean = mean[selected] + offsets
    native_fields = array(native['random'], (2*n,), 'Native field means')
    native_mean = native_fields[selected]
    native_cov = covariance(native['covariance'], (dimension, dimension),
                             'Native joint')
    native_fixed = array(native['fixed'], (5,), 'Native fixed parameters')
    xi, sa, ka, sb, kb = native_fixed
    nominal = np.array([np.sqrt(8) * np.exp(-ka), np.exp(sa),
                        np.sqrt(8) * np.exp(-kb), np.exp(sb)])
    effective = nominal.copy()
    effective[[1, 3]] *= np.sqrt(4 * np.pi) * np.exp([ka, kb])
    sd = np.sqrt(np.diag(cov)[:2*m])
    native_sd = np.sqrt(np.diag(native_cov)[:2*m])
    shape_mode = CONFIG['model']['xi_max'] * np.tanh(mean[-1])
    native_errors = dict(
        mu_mode_max_abs=maximum(station_mean[:m], native_mean[:m]),
        logsigma_mode_max_abs=maximum(station_mean[m:], native_mean[m:]),
        field_mode_max_standardized=float(np.max(abs(
            station_mean - native_mean) / sd)),
        station_sd_max_relative=float(np.max(abs(native_sd / sd - 1))),
        xi_mode_abs=abs(shape_mode - xi), jax_rho_tau=np.exp(mean[-5:-1]),
        native_rho_sigma=nominal, native_rho_effective_tau=effective,
        native_shape_mode=xi, jax_shape_mode=shape_mode)
    for key, value in native_errors.items():
        close(value, recorded['native_differences'][key],
              f'Native error {key}')
    tol = CONFIG['native_tolerances']
    native_matches = bool(maximum(station_mean, native_mean)
                          < tol['field_absolute']
                          and native_errors['station_sd_max_relative']
                          < tol['sd_relative']
                          and native_errors['xi_mode_abs'] < tol['xi_absolute']
                          and maximum(np.exp(mean[-5:-1]), effective)
                          < tol['hyper_absolute'])
    require(recorded['native_matches'] == native_matches,
            'Recorded native pass flag contradicts numerical evidence')
    with (case / 'station_comparison.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 2 * m, 'Wrong station comparison row count')
    for k, field in enumerate(('mu', 'logsigma')):
        for j in range(m):
            i = k * m + j
            row = rows[i]
            require(row['field'] == field and int(row['station']) == j
                    and int(row['vertex']) == ids[j], 'Station CSV ordering')
            expected = [data[field][j], station_mean[i], sd[i],
                        aligned_mean[selected[i]] + offsets[i],
                        np.sqrt(aligned_cov[i, i]), native_mean[i],
                        native_sd[i]]
            actual = [float(row[key]) for key in (
                'truth', 'jax_mode', 'jax_sd', 'aligned_mode', 'aligned_sd',
                'native_mode', 'native_sd')]
            close(actual, expected, 'Station CSV evidence')
    result = copy.deepcopy(recorded)
    result.update(checks=checks, checks_passed=passed,
                  native_differences={key: np.asarray(value).tolist()
                                      for key, value in native_errors.items()})
    return result


def verify_artifacts(root):
    manifest = read_json(root / 'artifact_manifest.json')
    require(manifest['config_sha256'] == file_hash(TEST_DIR / 'config.json'),
            'Protocol hash differs from frozen reference manifest')
    require(manifest['numerical_sources'] == source_hashes(),
            'Frozen results refer to different numerical source bytes')
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()
              and p.name != 'artifact_manifest.json'}
    require(actual == set(manifest['files']),
            'Frozen evidence file set differs')
    for relative, record in manifest['files'].items():
        path = (root / relative).resolve()
        require(path.is_relative_to(root.resolve()),
                'Manifest path escapes root')
        require(file_hash(path) == record['sha256'],
                f'Frozen artifact changed: {relative}')


def verify_saved(root=REFERENCE, seeds=None):
    """Verify selected cases, their independent inputs, and summaries.

    Parameters
    ----------
    root : pathlib.Path
        Frozen reference or writable result directory.
    seeds : sequence of int, optional
        Dataset seeds; the default verifies the full published protocol.

    Returns
    -------
    results : list of dict
        Verified comparisons with recomputed numerical errors.
    """
    root = Path(root).resolve()
    seeds = CONFIG['seeds'] if seeds is None else seeds
    if root == REFERENCE or (root / 'artifact_manifest.json').exists():
        verify_artifacts(root)
    results = [verify_case(root / f'seed_{seed}') for seed in seeds]
    signatures, selections = set(), set()
    for seed in seeds:
        with np.load(root / f'seed_{seed}/synthetic_data.npz') as data:
            digest = hashlib.sha256(data['observations'].tobytes()).hexdigest()
            signatures.add(digest)
            selections.add(tuple(data['station_vertices']))
    require(len(signatures) == len(seeds) == len(selections),
            'Datasets or station selections are duplicated')
    summary = read_json(root / 'summary.json') if (
        root / 'summary.json').exists() else None
    if isinstance(summary, dict):
        settings = summary['config']
        require(all(settings[k] == CONFIG[k] for k in
                    ('size', 'stations', 'blocks')), 'Saved summary protocol')
        require(set(seeds).issubset(settings['seeds']),
                'Requested seeds are absent from the saved summary')
        require(sorted(r['seed'] for r in summary['datasets'])
                == sorted(settings['seeds']), 'Saved summary seed set')
    if (isinstance(summary, dict)
            and set(summary['config']['seeds']) == set(seeds)):
        require(summary['status'] == 'completed' and not summary['failures'],
                'Saved batch is incomplete')
        require(len(summary['datasets']) == len(seeds), 'Saved summary count')
        for result in results:
            saved = [x for x in summary['datasets']
                     if x['seed'] == result['seed']]
            require(len(saved) == 1, 'Missing or duplicate seed in summary')
            for key, value in result['checks'].items():
                close(saved[0]['checks'][key], value, f'Summary error {key}')
        expected = dict(
            completed=len(results), failed=0,
            aligned_passes=sum(r['aligned_passed'] for r in results),
            native_matches=sum(r['native_matches'] for r in results))
        for key, value in expected.items():
            require(summary['aggregate'][key] == value,
                    f'Summary aggregate mismatch: {key}')
        for key in results[0]['checks']:
            value = max(r['checks'][key] for r in results)
            close(summary['aggregate']['worst_aligned_errors'][key], value,
                  f'Summary worst error {key}')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REFERENCE)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--summary-dir', type=Path)
    args = parser.parse_args()
    try:
        results = verify_saved(args.root, args.seeds)
        if args.summary_dir:
            frozen = ROOT / 'reference_results'
            require(not args.summary_dir.resolve().is_relative_to(frozen),
                    'Cannot overwrite frozen evidence')
            from run_batch import write_report
            args.summary_dir.mkdir(parents=True, exist_ok=True)
            keys = ('size', 'stations', 'blocks')
            settings = {key: CONFIG[key] for key in keys}
            settings['seeds'] = [r['seed'] for r in results]
            write_report(args.summary_dir, settings, results, [], 'completed')
    except (ValueError, KeyError, OSError, TypeError) as error:
        raise SystemExit(f'Verification failed: {error}') from error
    print(f'Verified {len(results)} datasets without JAX, R, or fitting.')
    print(f"Aligned passes: {sum(r['aligned_passed'] for r in results)}; "
          f"native exact matches: {sum(r['native_matches'] for r in results)}")


if __name__ == '__main__':
    main()
