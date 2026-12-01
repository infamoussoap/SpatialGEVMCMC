"""Run the Edinburgh comparison after pooled UK offsets are committed."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'nuts_comparison'
OUTPUT = ROOT / 'results/Edinburgh/workflow'
sys.path.insert(0, str(ROOT))


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def environment():
    values = dict(os.environ)
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
        values[name] = '2'

    values.update(JAX_ENABLE_X64='true', PYTHONDONTWRITEBYTECODE='1',
        PYTHONUNBUFFERED='1', MPLCONFIGDIR=str(
            ROOT / 'results/.cache/matplotlib'))
    return values


def prepare_inputs():
    """Refresh extraction metadata before freezing the first sampler target."""
    marker = OUTPUT / 'stages/prepare_inputs.json'
    signature = file_hash(ROOT
        / 'package/_shared/configurations/UK_mcmc.json')
    previous = read_json(marker, {})
    if previous.get('complete'):
        if previous['uk_configuration_sha256'] != signature:
            raise ValueError('UK configuration changed after preparation')
        return

    for name in ['mcmc', 'rstan_full']:
        folder = HERE / name
        if folder.exists() and any(folder.iterdir()):
            raise ValueError('Prepare inputs before starting the samplers; '
                             'existing output must first be inspected')

    command = [sys.executable, str(HERE / 'prepare.py')]
    log_path = OUTPUT / 'logs/prepare_inputs.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record = dict(complete=False, command=command, started_utc=now(),
                  uk_configuration_sha256=signature)
    write_json(marker, record)
    with log_path.open('a') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment(),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write_json(OUTPUT / 'status.json', dict(phase='prepare_inputs',
            controller_pid=os.getpid(), child_pid=process.pid,
            command=command, log=str(log_path), updated_utc=now()))
        code = process.wait()

    record.update(complete=code == 0, returncode=code, finished_utc=now(),
                  elapsed_s=time.perf_counter() - started)
    write_json(marker, record)
    if code:
        raise RuntimeError('Edinburgh input preparation failed; inspect '
                           + str(log_path))


def check_target():
    from nuts_comparison.model import load_model

    local = read_json(HERE / 'configuration.json')
    national = read_json(ROOT
        / 'package/_shared/configurations/UK_mcmc.json')
    for key in ['model', 'xi', 'seed']:
        if local[key] != national[key]:
            raise ValueError('Edinburgh and national UK settings differ')

    model = load_model()
    identity = dict(model_fingerprint=model.fingerprint,
        offsets=list(model.intercepts), shape_prior=model.xi_config.to_dict(),
        vertices=model.n_vertices, stations=model.n_stations,
        observations=len(model.data.values))
    prior = read_json(OUTPUT / 'target.json')
    if prior is not None and prior != identity:
        raise ValueError('The Edinburgh stage target changed')

    write_json(OUTPUT / 'target.json', identity)
    return identity


def freeze_inputs(identity):
    names = ['configuration.json', 'mesh.npz', 'data.npz', 'stations.csv',
        'annual_maxima.csv', 'station_matrix.npz', 'stan_data.json',
        'stan_export_metadata.json', 'spatial_gev.stan',
        'mcmc/final_verification.json', 'mcmc/summary.json',
        'mcmc/posterior/metadata.json', 'mcmc/posterior/draw_manifest.json']
    record = dict(model_fingerprint=identity['model_fingerprint'],
        protected_sha256={name: file_hash(HERE / name) for name in names},
        purpose='Frozen new-offset target and completed local reference')
    existing = read_json(HERE / 'input_identity.json')
    if existing is not None and existing != record:
        raise ValueError('Frozen Edinburgh inputs or reference changed')

    write_json(HERE / 'input_identity.json', record)


def command_stage(name, command, identity):
    marker = OUTPUT / 'stages' / (name + '.json')
    saved = read_json(marker, {})
    if saved.get('complete'):
        if saved['model_fingerprint'] != identity['model_fingerprint']:
            raise ValueError('A completed stage targets different offsets')
        return

    log_path = OUTPUT / 'logs' / (name + '.log')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record = dict(stage=name, command=command, started_utc=now(),
        complete=False, model_fingerprint=identity['model_fingerprint'])
    write_json(marker, record)
    print(f'[{now()}] Edinburgh stage: {name}', flush=True)

    with log_path.open('a') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment(),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write_json(OUTPUT / 'status.json', dict(phase=name,
            controller_pid=os.getpid(), child_pid=process.pid,
            command=command, log=str(log_path), updated_utc=now()))
        returncode = process.wait()

    record.update(returncode=returncode, finished_utc=now(),
                  elapsed_s=time.perf_counter() - started,
                  complete=returncode == 0)
    write_json(marker, record)
    if returncode:
        raise RuntimeError(f'Edinburgh {name} failed; inspect {log_path}')


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prepare_inputs()
    identity = check_target()
    if read_json(OUTPUT / 'complete.json', {}).get('complete'):
        return

    python = sys.executable
    command_stage('export', [python, str(HERE / 'export_stan.py')], identity)
    command_stage('lr_s_hmc', [python, str(HERE / 'run_mcmc.py')], identity)
    freeze_inputs(identity)

    command = [python, str(HERE / 'run_rstan_full.py'), '--run',
        '--warmup', '5000', '--seed', '0', '--maximum-samples', '5000']
    if (HERE / 'rstan_full/configuration.json').exists():
        command.append('--resume')
    command_stage('nuts', command, identity)
    command_stage('verification_and_comparison',
        [python, str(HERE / 'finalize_rstan.py')], identity)
    command_stage('batch_sensitivity',
        [python, str(HERE / 'review_sample_agreement.py')], identity)
    command_stage('extreme_density_validation',
        ['Rscript', str(HERE / 'check_posterior_target.R')], identity)
    command_stage('markdown_report',
        [python, str(HERE / 'write_comparison_markdown.py')], identity)

    checks = {name: read_json(HERE / name) for name in [
        'rstan_full/final_verification.json',
        'rstan_full/native_checkpoint_verification.json',
        'comparison/target_validation.json']}
    if not all(record['passed'] for record in checks.values()):
        raise ValueError('One or more final Edinburgh checks failed')

    nuts = read_json(HERE / 'rstan_full/summary.json')
    config = read_json(HERE / 'rstan_full/configuration.json')
    if (config['model_fingerprint'] != identity['model_fingerprint']
            or config['warmup'] != 5000 or config['seed'] != 0
            or config['maximum_samples'] != 5000
            or nuts['retained_per_chain'] != 5000
            or not nuts['complete']):
        raise ValueError('The final NUTS protocol or target differs')

    record = dict(complete=True, finished_utc=now(), target=identity,
        primary_protocol=dict(warmup=5000, seed=0, adapt_delta=.995,
            initial_retained_per_chain=5000, maximum_samples=5000,
            adaptive_extensions=False),
        nuts_retained_per_chain=nuts['retained_per_chain'],
        diagnostic_screen_passed=nuts['diagnostic_screen_passed'],
        nuts_sampler_diagnostics_acceptable=nuts[
            'sampler_diagnostics_acceptable'],
        comparison_conclusions=read_json(
            HERE / 'comparison/conclusions.json'),
        all_output_checks_passed=True,
        historical_pilot_divergence_rates_reused=False)
    write_json(OUTPUT / 'complete.json', record)
    write_json(OUTPUT / 'status.json', dict(phase='complete', **record))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', required=True)
    parser.parse_args()
    try:
        run()
    except Exception as error:
        write_json(OUTPUT / 'status.json', dict(phase='failed',
            complete=False, updated_utc=now(), error=str(error),
            traceback=traceback.format_exc()))
        raise

    # Pilot validation reads the finished primary run and acquires its lock.
    pilots = [sys.executable, '-m', 'nuts_comparison.run_acceptance_pilots']
    subprocess.run([*pilots, '--run'], cwd=ROOT, env=environment(), check=True)
    builder = ROOT / 'paper_support/scripts/build_nuts_assets.py'
    subprocess.run([sys.executable, str(builder)], cwd=ROOT, env=environment(),
                   check=True)
