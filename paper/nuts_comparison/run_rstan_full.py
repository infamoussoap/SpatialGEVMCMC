"""Run MAP-initialized dense NUTS with checkpointed production sampling."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / 'rstan_full'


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


def status(phase, **values):
    record = read_json(OUTPUT / 'status.json', {})
    record.update(phase=phase, updated_utc=now(), controller_pid=os.getpid(),
                  **values)
    write_json(OUTPUT / 'status.json', record)
    print(f'[{now()}] {phase}: {json.dumps(values)}', flush=True)


def alive(pid):
    if not pid:
        return False

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def environment():
    values = dict(os.environ)
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'STAN_NUM_THREADS'):
        values[name] = '1'

    values.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                  MPLCONFIGDIR=str(OUTPUT / '.cache/matplotlib'))
    return values


def configure(warmup=5000, seed=0, maximum_samples=5000):
    path = OUTPUT / 'configuration.json'
    saved = read_json(path)
    names = ['spatial_gev.stan', 'stan_data.json', 'stan_validation.json',
             'stan_export_metadata.json', 'stan_continuation_bridge.cpp.in',
             'build_stan_bridge.R', 'validate_stan_bridge.R',
             'prepare_nuts_map.R', 'check_nuts_map.py',
             'rstan_worker.R', 'assess_rstan.py', 'run_rstan_full.py']
    hashes = {name: file_hash(HERE / name) for name in names}
    if saved:
        if saved['source_sha256'] != hashes:
            raise ValueError('Saved run sources changed; preserve this run')
        if (saved['warmup'] != warmup or saved['seed'] != seed
                or saved['maximum_samples'] != maximum_samples):
            raise ValueError('Requested sampling protocol differs from saved')

        return saved

    exported = read_json(HERE / 'stan_export_metadata.json')
    config = dict(chains=4, parallel_chains=4, seed=seed,
        seed_selection='Predeclared master seed',
        warmup=warmup, initial_samples=5000, maximum_samples=maximum_samples,
        extension=1000, refresh=100, max_treedepth=10,
        metric='dense_e', adapt_delta=0.995, stepsize=1.0,
        stepsize_jitter=0.0, adapt_gamma=0.05, adapt_kappa=0.75,
        adapt_t0=10.0, adapt_init_buffer=75, adapt_term_buffer=50,
        adapt_window=25, init='MAP', init_radius=2.0, thin=1,
        algorithm='NUTS', threads_per_chain=1,
        preconditioning=dict(method='nuts_from_map',
            reference='https://arxiv.org/pdf/2608.05425', appendix='C',
            map_seed=0, jacobian=True, precision_eigenvalue_floor=1e-8,
            initial_inverse_metric='MAP-Hessian',
            warmup_adaptation=True,
            file=str(OUTPUT / 'preconditioning/map.rds')),
        data_file=str(HERE / 'stan_data.json'),
        model_fingerprint=exported['model_fingerprint'],
        stopping_criterion=dict(rhat_strictly_below=1.01,
                               ess_bulk_min=400, ess_tail_min=400),
        nuts_warnings='Reported separately from the UK R-hat/ESS screen',
        fixed_retained_length=maximum_samples == 5000,
        continuation=('Same native Stan sampler, metric, final step size, '
                      'and RNG stream; no additional warmup'),
        source_sha256=hashes)
    write_json(path, config)
    for name in hashes:
        target = OUTPUT / 'sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / name, target)
    return config


def check_environment():
    required = ['numpy', 'scipy', 'pandas', 'jax', 'arviz', 'xarray']
    missing = [name for name in required
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('Use the project Python environment; missing: '
                           + ', '.join(missing))
    if shutil.which('Rscript') is None:
        raise RuntimeError('Rscript is required for the Stan workers')


def validate_backend(config):
    path = HERE / 'stan_bridge_build/parity_validation.json'
    expected = {name: file_hash(HERE / name) for name in (
        'spatial_gev.stan', 'stan_continuation_bridge.cpp.in')}

    def matches(record):
        return (record is not None and record.get('passed')
                and record.get('metric') == config['metric']
                and record.get('adapt_delta') == config['adapt_delta']
                and record.get('source_sha256') == expected)

    subprocess.run(['Rscript', str(HERE / 'validate_stan_bridge.R')],
        cwd=ROOT, env=environment(), check=True)

    parity = read_json(path)
    if not matches(parity):
        raise RuntimeError('Native Stan/rstan parity check is missing')

    return parity


def prepare_preconditioner():
    validation = read_json(OUTPUT / 'preconditioning/validation.json', {})
    config = read_json(OUTPUT / 'configuration.json')
    if (validation.get('passed')
            and validation.get('model_fingerprint')
            == config['model_fingerprint']
            and (OUTPUT / 'preconditioning/map.rds').exists()):
        return read_json(OUTPUT / 'preconditioning/summary.json')

    subprocess.run(['Rscript', str(HERE / 'prepare_nuts_map.R'), str(OUTPUT)],
        cwd=ROOT, env=environment(), check=True)
    subprocess.run([sys.executable, str(HERE / 'check_nuts_map.py')],
        cwd=ROOT, env=environment(), check=True)
    return read_json(OUTPUT / 'preconditioning/summary.json')


def launch(warmup=5000, seed=0, maximum_samples=5000, resume=False):
    check_environment()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read_json(OUTPUT / 'launch.json', {})
        if alive(previous.get('controller_pid')):
            print(json.dumps(dict(already_running=True, **previous)))
            return

        if read_json(OUTPUT / 'summary.json', {}).get('complete'):
            raise RuntimeError('This run is complete; its outputs are kept')

        command = [sys.executable, '-u', str(Path(__file__).resolve()),
            '--run', '--warmup', str(warmup), '--seed', str(seed),
            '--maximum-samples', str(maximum_samples)]
        if resume:
            command.append('--resume')
        with (OUTPUT / 'run.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=environment(),
                stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)

        awake = None
        if shutil.which('caffeinate'):
            awake = subprocess.Popen(['caffeinate', '-i', '-w',
                str(process.pid)], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True)

        record = dict(controller_pid=process.pid, command=command,
            launched_utc=now(), caffeinate_pid=None if awake is None
            else awake.pid, log=str(OUTPUT / 'run.log'))
        write_json(OUTPUT / 'launch.json', record)
        print(json.dumps(record, indent=2))


def wait_for_initialization(process, chain):
    deadline = time.monotonic() + 120
    folder = OUTPUT / 'chains' / f'chain_{chain}'
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Chain {chain} exited during initialization')

        progress = read_json(folder / 'progress.json', {})
        if progress.get('pid') == process.pid:
            if progress.get('phase') == 'failed':
                raise RuntimeError('Chain initialization failed: '
                                   + json.dumps(progress))
            initialized = read_json(folder / 'initialization.json', {})
            if initialized.get('passed'):
                print(f'[{now()}] Chain {chain} backend initialized.',
                      flush=True)
                return

        time.sleep(0.25)

    raise TimeoutError(f'Chain {chain} initialization timed out')


def worker_progress(chains):
    return [read_json(OUTPUT / 'chains' / f'chain_{chain}' / 'progress.json',
                      dict(chain=chain, phase='starting'))
            for chain in range(1, chains + 1)]


def wait_for_block(processes, target, chains):
    while True:
        records = worker_progress(chains)
        failed = [row for row, process in zip(records, processes)
                  if row.get('phase') == 'failed'
                  and row.get('pid') == process.pid]
        if failed:
            raise RuntimeError('Chain failure: ' + json.dumps(failed))

        ready = [OUTPUT / 'chains' / f'chain_{chain}'
                 / f'ready_{target:05d}.json'
                 for chain in range(1, chains + 1)]
        if all(path.exists() for path in ready):
            rows = [read_json(path) for path in ready]
            for chain, row in enumerate(rows, 1):
                expected = (OUTPUT / 'segments' / f'retained_{target:05d}'
                            / f'chain_{chain}.csv')
                if (row['chain'] != chain or row['retained'] != target
                        or row['target'] != target
                        or Path(row['csv_path']).resolve() != expected):
                    raise ValueError('Invalid chain readiness record')

            return rows

        for chain, process in enumerate(processes, 1):
            if process.poll() is not None:
                raise RuntimeError(f'Chain {chain} exited early with '
                                   f'code {process.returncode}')

        write_json(OUTPUT / 'progress.json', dict(updated_utc=now(),
            target_retained_per_chain=target, chains=records))
        time.sleep(5)


def prepare_recovery(config):
    """Preserve interrupted warmup and retain frozen production prefixes."""
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    recovery = OUTPUT / 'recovery' / stamp
    workers = read_json(OUTPUT / 'workers.json', {}).get('pids', [])
    if any(alive(pid) for pid in workers):
        raise RuntimeError('Previous workers are still alive')

    recovered, restarted = [], []
    for chain in range(1, config['chains'] + 1):
        folder = OUTPUT / 'chains' / f'chain_{chain}'
        if (folder / 'checkpoint.rds').exists():
            recovered.append(chain)
        elif folder.exists() and any(folder.iterdir()):
            for path in (OUTPUT / 'segments').glob(f'*/chain_{chain}.csv'):
                raise RuntimeError('Production CSV lacks a checkpoint: '
                                   + str(path))

            destination = recovery / 'incomplete_warmup' / folder.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(destination)
            restarted.append(chain)

    for path in [OUTPUT / 'STOP.json', *sorted(
            (OUTPUT / 'decisions').glob('after_*.json'))]:
        if not path.exists():
            continue
        if path.name != 'STOP.json' and read_json(path)['action'] != 'stop':
            continue

        destination = recovery / path.relative_to(OUTPUT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)

    write_json(recovery / 'recovery.json', dict(created_utc=now(),
        frozen_production_chains=recovered,
        restarted_incomplete_warmup_chains=restarted,
        production_draws_discarded=False,
        model_fingerprint=config['model_fingerprint']))


def run(warmup=5000, seed=0, maximum_samples=5000, resume=False):
    check_environment()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    processes = []
    job_started = time.perf_counter()
    try:
        config = configure(warmup, seed, maximum_samples)
        if read_json(OUTPUT / 'summary.json', {}).get('complete'):
            return

        if resume:
            prepare_recovery(config)
        elif (OUTPUT / 'STOP.json').exists():
            raise RuntimeError('A prior stop record exists; inspect it first')

        status('preparing_map_initialization', complete=False,
               chains=config['chains'], configuration=config)
        preconditioning = prepare_preconditioner()
        status('preparing_native_sampler', complete=False,
               chains=config['chains'], configuration=config)
        parity = validate_backend(config)
        write_json(OUTPUT / 'backend_validation.json', parity)
        status('warmup_and_sampling', warmup_per_chain=config['warmup'],
               target_retained_per_chain=config['initial_samples'],
               metric=config['metric'],
               adapt_delta=config['adapt_delta'], max_treedepth=10,
               progress_every=100)
        with (OUTPUT / 'run.log').open('a') as log:
            for chain in range(1, config['chains'] + 1):
                command = ['Rscript', str(HERE / 'rstan_worker.R'),
                           str(OUTPUT), str(chain)]
                processes.append(subprocess.Popen(command, cwd=ROOT,
                    env=environment(), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT))
                write_json(OUTPUT / 'workers.json', dict(
                    pids=[process.pid for process in processes]))
                # Rcpp rewrites a shared cache index when loading a backend.
                wait_for_initialization(processes[-1], chain)
        target, segments, history = config['initial_samples'], [], []
        prior_target = 0
        while True:
            ready = wait_for_block(processes, target, config['chains'])
            relative = f'segments/retained_{target:05d}'
            segments.append(dict(directory=relative,
                samples=target - prior_target,
                warmup=config['warmup'] if not prior_target else 0,
                csv_warmup_rows=0,
                chain_files=[f'{relative}/chain_{chain}.csv'
                             for chain in range(1, config['chains'] + 1)]))
            manifest = dict(chains=config['chains'], segments=segments,
                retained_per_chain=target, max_treedepth=10,
                model_fingerprint=config['model_fingerprint'],
                sampling_wall_s=max(row['sampling_s'] for row in ready),
                chain_timing=ready)
            write_json(OUTPUT / 'draw_manifest.json', manifest)
            status('checking_convergence', retained_per_chain=target)
            subprocess.run([sys.executable, str(HERE / 'assess_rstan.py'),
                str(OUTPUT / 'draw_manifest.json')], cwd=ROOT,
                env=environment(), check=True)
            assessment = read_json(OUTPUT / 'convergence' / str(target)
                                   / 'summary.json')
            history.append(assessment)
            write_json(OUTPUT / 'convergence_history.json', history)
            passed = assessment['passed']
            fixed = config['fixed_retained_length']
            stop = fixed or passed or target >= config['maximum_samples']
            decision = dict(action='stop' if stop else 'continue',
                retained_per_chain=target, diagnostic_screen_passed=passed,
                decided_utc=now())
            if stop:
                decision['reason'] = ('fixed_length_completed' if fixed else
                    'diagnostic_screens_passed' if passed else
                    'sampling_cap_reached')

            if not stop:
                decision['next_target'] = target + config['extension']

            write_json(OUTPUT / 'decisions' / f'after_{target:05d}.json',
                       decision)
            if stop:
                for process in processes:
                    code = process.wait(timeout=60)
                    if code:
                        raise RuntimeError('A chain failed during shutdown')

                summary = dict(complete=True, chains=config['chains'],
                    warmup_per_chain=config['warmup'],
                    retained_per_chain=target,
                    total_retained_draws=target * config['chains'],
                    diagnostic_screen_passed=passed,
                    sampler_diagnostics_acceptable=assessment['nuts'][
                        'sampler_diagnostics_acceptable'],
                    stopping_reason=decision['reason'],
                    fixed_retained_length=fixed, convergence=assessment,
                    chain_timing=ready,
                    preconditioning=preconditioning,
                    controller_wall_s=time.perf_counter() - job_started,
                    finished_utc=now())
                write_json(OUTPUT / 'summary.json', summary)
                status('complete', **summary)
                return

            status('extending_sampling', retained_per_chain=target,
                   next_target=decision['next_target'],
                   warmup_repeated=False, metric_and_rng_preserved=True)
            prior_target, target = target, decision['next_target']
    except BaseException as error:
        write_json(OUTPUT / 'STOP.json', dict(reason=str(error),
                                             created_utc=now()))
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)

        status('failed', complete=False, error=str(error),
               traceback=traceback.format_exc())
        raise


def monitor():
    launch_record = read_json(OUTPUT / 'launch.json', {})
    print(json.dumps(dict(
        controller_alive=alive(launch_record.get('controller_pid')),
        launch=launch_record, status=read_json(OUTPUT / 'status.json'),
        progress=read_json(OUTPUT / 'progress.json'),
        chains=worker_progress(4), summary=read_json(OUTPUT / 'summary.json')),
        indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--launch', action='store_true')
    group.add_argument('--run', action='store_true')
    group.add_argument('--monitor', action='store_true')
    parser.add_argument('--warmup', type=int, choices=[3000, 5000],
                        default=5000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--maximum-samples', type=int, choices=[5000, 20000],
                        default=5000)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.launch:
        launch(args.warmup, args.seed, args.maximum_samples, args.resume)
    elif args.run:
        run(args.warmup, args.seed, args.maximum_samples, args.resume)
    else:
        monitor()


if __name__ == '__main__':
    main()
