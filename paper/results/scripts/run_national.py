"""Resume one country's pooled-offset posterior comparison to completion.

Both inference configurations must specify the same model. The parent
workflow controls country order. Checkpoints are reused only within a
matching target.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
COUNTRIES = ['UK', 'France', 'Canada']
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '2'
os.environ['JAX_ENABLE_X64'] = 'true'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = '/tmp/lrgev-paper-matplotlib-tex'
os.environ['NUMBA_CACHE_DIR'] = '/tmp/lrgev-vbc-numba'
sys.path.insert(0, str(ROOT))


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def run_command(command):
    print(f'[{now()}] Running: {command}', flush=True)
    subprocess.run(command, cwd=ROOT, env=dict(os.environ), check=True)


def archive_partial(folder, stage):
    if not folder.exists() or not any(folder.iterdir()):
        return

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target = stage / 'partial_outputs' / f'{folder.name}_{stamp}'
    target.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(target)
    print(f'Preserved incomplete output at {target}', flush=True)


def verify_target(dataset):
    from package._shared.targets import load_target

    model, audit, settings = load_target(dataset)
    laplace = read_json(ROOT / 'package/_shared/configurations'
                        / f'{dataset}_l_mq.json')
    for name in ['model', 'xi', 'seed']:
        if settings[name] != laplace[name]:
            raise ValueError(f'MCMC and L-MQ {name} differ for {dataset}')

    identity = dict(dataset=dataset, model_fingerprint=model.fingerprint,
        offsets=list(model.intercepts), mesh_vertices=model.n_vertices,
        stations=model.n_stations, observed_maxima=len(model.data.values),
        source_csv_sha256=audit['source_csv_sha256'],
        mesh_sha256=audit['mesh_sha256'],
        stations_sha256=audit['stations_sha256'])
    return identity


def verify_mcmc(case, fingerprint):
    import numpy as np

    folder = case / 'mcmc'
    summary = read_json(folder / 'summary.json')
    complete = read_json(folder / 'completion_verification.json')
    metadata = read_json(folder / 'posterior/metadata.json')
    if not summary or not summary.get('complete'):
        raise RuntimeError('National MCMC has not completed')
    if (not complete or not complete.get('complete')
            or not metadata or not metadata.get('complete')
            or metadata.get('model_fingerprint') != fingerprint):
        raise RuntimeError('Completed MCMC does not match the current target')

    samples, chains = summary['samples_per_chain'], summary['chains']
    minimum = 10000 if case.name == 'Canada' else 5000
    if samples < minimum or (samples - minimum) % 1000:
        raise RuntimeError('National MCMC retained length violates its policy')
    if chains != 5 or complete['retained_per_chain'] != samples:
        raise RuntimeError('National MCMC chain or retained counts differ')
    if (not summary['diagnostic_screen_passed']
            and summary['stopping_reason'] != 'sampling_cap_reached'):
        raise RuntimeError('MCMC stopped before the prescribed screen or cap')
    if (not summary['diagnostic_screen_passed']
            and samples != summary['maximum_samples']):
        raise RuntimeError('A failed MCMC screen did not reach its cap')

    shapes = {}
    for name in ['theta', 'mesh_mu', 'mesh_logsigma', 'hyper_samples',
                 'xi_samples', 'log_posterior', 'accepted',
                 'accept_probability', 'invalid_proposal']:
        array = np.load(folder / 'posterior' / f'{name}.npy', mmap_mode='r')
        if array.shape[:2] != (chains, samples):
            raise RuntimeError(f'Incomplete retained array: {name}')
        if name in ['hyper_samples', 'xi_samples', 'log_posterior']:
            if not np.isfinite(array).all():
                raise RuntimeError(f'Nonfinite retained values: {name}')
        shapes[name] = list(array.shape)

    protocol = read_json(folder / 'protocol_checks.json', {})
    if (not protocol.get('passed')
            or protocol.get('model_fingerprint') != fingerprint):
        raise RuntimeError('The national warmup/frozen protocol differs')
    verification = dict(dataset=case.name, passed=True,
        model_fingerprint=fingerprint, retained_per_chain=samples,
        chains=chains, diagnostic_screen_passed=summary[
            'diagnostic_screen_passed'], stopping_reason=summary[
            'stopping_reason'], protocol_passed=True, array_shapes=shapes,
        retained_density_and_hyperparameters_finite=True,
        physical_field_finiteness_checked_by_sampler_screen=True,
        checked_utc=now())
    write_json(folder / 'final_verification.json', verification)
    return verification


def fit_approximations(dataset, case, stage, fingerprint):
    import numpy as np

    mq, tmc = case / 'l_mq', case / 'l_mq_tmc'
    script = ROOT / 'results/scripts/fit_approximations.py'
    report = read_json(mq / 'baseline_report.json')
    saved = mq / 'baseline_mq.npz'
    if report and saved.exists():
        if report.get('model_fingerprint') != fingerprint:
            raise RuntimeError('Saved Laplace fit targets different offsets')
    else:
        archive_partial(mq, stage)
        run_command([sys.executable, str(script), dataset, '--method', 'l_mq'])
        report = read_json(mq / 'baseline_report.json')

    if (report.get('model_fingerprint') != fingerprint
            or not report['marginal_optimizer_success']
            or report['final_regularization'] != 0
            or report['conditional']['final_regularization'] != 0
            or report['conditional']['minimum_support'] <= 0):
        raise RuntimeError('The Laplace fit failed its numerical checks')
    with np.load(saved) as arrays:
        if any(not np.isfinite(arrays[name]).all() for name in arrays.files):
            raise RuntimeError('Nonfinite saved Laplace construction')
        if np.linalg.eigvalsh(arrays['theta_covariance']).min() <= 0:
            raise RuntimeError('Laplace hyperparameter covariance is not PD')

    identity = read_json(tmc / 'target_identity.json')
    ready = (tmc / 'TAYLOR_THIRD.npz').exists()
    ready &= (tmc / 'TAYLOR_THIRD_report.json').exists()
    if identity and identity['model_fingerprint'] != fingerprint:
        raise RuntimeError('Saved TMC targets different offsets')
    if (not ready or not identity
            or identity['baseline_sha256'] != sha256(saved)):
        archive_partial(tmc, stage)
        run_command([sys.executable, str(script), dataset,
                     '--method', 'l_mq_tmc'])
        write_json(tmc / 'target_identity.json', dict(
            model_fingerprint=fingerprint, baseline_sha256=sha256(saved)))

    report = read_json(tmc / 'TAYLOR_THIRD_report.json')
    if (not report['exact_supported_likelihood']
            or report['continuation_used'] or report['covariance_updated']
            or report['hyperparameters_updated']):
        raise RuntimeError('TMC does not follow the prescribed correction')
    with np.load(tmc / 'TAYLOR_THIRD.npz') as arrays:
        if any(not np.isfinite(arrays[name]).all() for name in arrays.files):
            raise RuntimeError('Nonfinite TMC correction')


def evaluate_case(dataset, case, fingerprint):
    folder = case / 'comparison'
    marker = folder / 'target_identity.json'
    identity = read_json(marker)
    if identity and identity.get('model_fingerprint') != fingerprint:
        raise RuntimeError('Saved evaluation targets different offsets')

    complete = read_json(folder / 'evaluation_complete.json')
    if complete:
        if not identity or not complete.get('complete'):
            raise RuntimeError('Completed evaluation lacks target identity')
        return

    write_json(marker, dict(model_fingerprint=fingerprint,
        baseline_sha256=sha256(case / 'l_mq/baseline_mq.npz'),
        correction_sha256=sha256(case / 'l_mq_tmc/TAYLOR_THIRD.npz')))
    run_command([sys.executable, str(ROOT / 'results/scripts/evaluate.py'),
                 dataset])
    complete = read_json(folder / 'evaluation_complete.json', {})
    if (not complete.get('complete') or complete['approximate_draws'] != 20000
            or not complete['paired_approximation_draws']
            or complete['mcmc_used_for_fitting']):
        raise RuntimeError('The paired posterior evaluation is incomplete')


def fit_vbc(dataset, case, stage, fingerprint):
    folder = ROOT / 'vbc_comparison' / dataset
    complete = read_json(folder / 'complete.json')
    report = read_json(folder / 'report.json', {})
    if report and report.get('model_fingerprint') != fingerprint:
        raise RuntimeError('Saved VBC fit targets different offsets')
    if not complete or not complete.get('complete'):
        run_command([sys.executable,
                     str(ROOT / 'vbc_comparison/scripts/run_fits.py'),
                     dataset])
        report = read_json(folder / 'report.json')

    if (not report['converged'] or not report['numerical_reliable']
            or not all(item['passed'] for item in report[
                'quadrature_comparisons'])
            or not all(item['report']['converged'] for item in report[
                'continuation_sensitivity'])):
        raise RuntimeError('VBC optimization/quadrature checks failed')
    if (report['covariance_updated'] or report['hyperparameters_updated']
            or report['mcmc_used_for_fitting']):
        raise RuntimeError('VBC changed the prescribed inference protocol')

    run_command([sys.executable,
        str(ROOT / 'vbc_comparison/scripts/verify_sources.py'),
        '--datasets', dataset, '--output',
        str(stage / 'source_identity.json')])

    sys.path.insert(0, str(ROOT / 'vbc_comparison/scripts'))
    from compare_cdfs import analyze_case, plot_local, plot_regions

    comparison = analyze_case(dataset, ROOT / 'vbc_comparison', 256)
    plot_local(comparison, ROOT / 'vbc_comparison')
    for north in [True, False]:
        for difference in [False, True]:
            plot_regions([comparison], folder, north, difference)

    report_path = folder / 'report.json'
    return dict(model_fingerprint=fingerprint,
        numerical_reliable=report['numerical_reliable'],
        continuation_stable=report['continuation_stable'],
        report_sha256=sha256(report_path),
        regional_metrics_sha256=sha256(folder / 'regional_metrics.csv'))


def run_case(dataset):
    stage = ROOT / 'results' / dataset / 'workflow'
    stage.mkdir(parents=True, exist_ok=True)
    lock = (stage / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = stage / 'status.json'

    def status(phase, **extra):
        record = read_json(status_path, {})
        record.update(dataset=dataset, phase=phase, updated_utc=now(),
                      runner_pid=os.getpid())
        record.update(extra)
        write_json(status_path, record)
        print(f'[{now()}] {dataset}: {phase}', flush=True)

    try:
        status('checking_target')
        identity = verify_target(dataset)
        previous = read_json(stage / 'target_identity.json')
        if previous and previous != identity:
            raise RuntimeError('This stage already records a different target')
        write_json(stage / 'target_identity.json', identity)
        fingerprint = identity['model_fingerprint']
        case = ROOT / 'results' / dataset
        case.mkdir(parents=True, exist_ok=True)

        status('mcmc', model_fingerprint=fingerprint)
        run_command([sys.executable,
                     str(ROOT / 'results/scripts/run_segmented_mcmc.py'),
                     dataset])
        mcmc = verify_mcmc(case, fingerprint)
        status('approximations', mcmc=mcmc)
        fit_approximations(dataset, case, stage, fingerprint)
        status('evaluation')
        evaluate_case(dataset, case, fingerprint)
        status('vbc')
        vbc = fit_vbc(dataset, case, stage, fingerprint)
        completion = dict(complete=True, dataset=dataset,
            model_fingerprint=fingerprint, completed_utc=now(),
            mcmc=mcmc, vbc=vbc, approximate_draws=20000,
            all_inference_stages_complete=True,
            reference_screen_passed=mcmc['diagnostic_screen_passed'])
        write_json(stage / 'complete.json', completion)
        status('complete', **completion)
        return completion
    except Exception as error:
        status('failed', error=str(error), traceback=traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=COUNTRIES)
    args = parser.parse_args()
    run_case(args.dataset)


if __name__ == '__main__':
    main()
