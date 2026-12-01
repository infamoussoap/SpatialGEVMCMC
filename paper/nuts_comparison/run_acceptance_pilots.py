"""Run matched Edinburgh NUTS acceptance pilots without changing main fits.

Each pilot uses the main target, MAP/Hessian initialization, four chains,
seed zero, 5,000 warmup and exactly 5,000 retained draws per chain.
Only the adaptation target differs. Generated runtime helpers preserve
the canonical sources and validate each backend against stock Stan.
"""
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / 'pilots'
MAIN = HERE / 'rstan_full'
WORKFLOW = ROOT / 'results/Edinburgh/workflow'
TARGETS = [.8, .9, .95]
RENDERED = {'run_rstan_full.py', 'rstan_worker.R',
            'stan_continuation_bridge.cpp.in', 'validate_stan_bridge.R'}
SUBSTITUTIONS = {'run_rstan_full.py': 1, 'rstan_worker.R': 1,
    'stan_continuation_bridge.cpp.in': 2, 'validate_stan_bridge.R': 4}
COPIED = ['run_rstan_full.py', 'rstan_worker.R',
    'stan_continuation_bridge.cpp.in', 'build_stan_bridge.R',
    'validate_stan_bridge.R', 'prepare_nuts_map.R', 'check_nuts_map.py',
    'assess_rstan.py', 'finalize_rstan.py', 'verify_nuts_checkpoints.R',
    'check_posterior_target.py', 'check_posterior_target.R']
LINKED = ['rlib', 'stan_model_cache', 'spatial_gev.stan', 'stan_data.json',
    'stan_export_metadata.json', 'stan_validation.json', 'configuration.json',
    'input_identity.json', 'mesh.npz', 'data.npz', 'station_matrix.npz',
    'stations.csv', 'annual_maxima.csv', 'mcmc']


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def environment():
    values = dict(os.environ)
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
        values[name] = '1'
    values['PYTHONPATH'] = (str(ROOT) + os.pathsep
                           + values.get('PYTHONPATH', ''))
    values['PYTHONUNBUFFERED'] = '1'
    return values


def update_status(phase, **values):
    record = dict(phase=phase, updated_utc=now(), controller_pid=os.getpid(),
                  **values)
    write_json(OUTPUT / 'status.json', record)
    print(json.dumps(record), flush=True)


def check_main(wait):
    while True:
        complete = read_json(WORKFLOW / 'complete.json', {})
        status = read_json(WORKFLOW / 'status.json', {})
        if complete.get('complete'):
            with (WORKFLOW / 'run.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    pass
        if status.get('phase') == 'failed':
            raise RuntimeError('Main comparison failed; inspect its logs')
        if not wait:
            raise RuntimeError('Complete the main Edinburgh comparison first')
        update_status('waiting_for_main', main_phase=status.get('phase'))
        time.sleep(10)

    config = read_json(MAIN / 'configuration.json')
    summary = read_json(MAIN / 'summary.json')
    assert complete['all_output_checks_passed']
    assert config['chains'] == 4 and config['seed'] == 0
    assert config['warmup'] == config['maximum_samples'] == 5000
    assert config['adapt_delta'] == .995
    assert summary['complete'] and summary['retained_per_chain'] == 5000
    assert config['model_fingerprint'] == complete['target'][
        'model_fingerprint']
    for name, expected in config['source_sha256'].items():
        if file_hash(HERE / name) != expected:
            raise ValueError('Canonical source changed: ' + name)
    identity = read_json(HERE / 'input_identity.json')
    for name, expected in identity['protected_sha256'].items():
        if file_hash(HERE / name) != expected:
            raise ValueError('Main input or reference changed: ' + name)
    return config, complete


def relative_link(target, source):
    expected = Path(os.path.relpath(source, target.parent))
    if target.is_symlink():
        if target.readlink() != expected:
            raise ValueError('Runtime link differs: ' + str(target))
    elif target.exists():
        raise ValueError('Expected a generated runtime link: ' + str(target))
    else:
        target.symlink_to(expected, target_is_directory=source.is_dir())


def prepare_runtime(folder, target, config, warmup=5000):
    runtime = folder / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    substitutions = {}
    for name in COPIED:
        source = HERE / name
        text = source.read_text()
        if name in RENDERED:
            count = text.count('0.995')
            if count != SUBSTITUTIONS[name]:
                raise ValueError('Adaptation source count changed: ' + name)
            text = text.replace('0.995', repr(target))
            substitutions[name] = count
        destination = runtime / name
        if destination.exists() and destination.read_text() != text:
            raise ValueError('Saved pilot runtime differs: ' + name)
        destination.write_text(text)

    for name in LINKED:
        relative_link(runtime / name, HERE / name)
    relative_link(runtime / 'rstan_full', folder)
    validation = folder / 'target_validation'
    validation.mkdir(exist_ok=True)
    relative_link(runtime / 'comparison', validation)

    preconditioning = folder / 'preconditioning'
    preconditioning.mkdir(exist_ok=True)
    for name in ['map.rds', 'map.json', 'summary.json', 'validation.json']:
        source = MAIN / 'preconditioning' / name
        destination = preconditioning / name
        if (destination.exists()
                and file_hash(destination) != file_hash(source)):
            raise ValueError('The pilot MAP differs from the main MAP')
        shutil.copy2(source, destination)
    check = read_json(preconditioning / 'validation.json')
    assert check['passed']
    assert check['model_fingerprint'] == config['model_fingerprint']

    record = dict(model_fingerprint=config['model_fingerprint'],
        adapt_delta=target, warmup_per_chain=warmup,
        only_numerical_protocol_change=('adapt_delta' if warmup == 5000
                                       else 'warmup'),
        canonical_sources_unchanged=True, substitutions=substitutions,
        source_sha256={name: file_hash(HERE / name) for name in COPIED},
        rendered_sha256={name: file_hash(runtime / name) for name in COPIED},
        shared_map_sha256=file_hash(preconditioning / 'map.rds'),
        driver_sha256=file_hash(Path(__file__)))
    existing = read_json(folder / 'runtime_manifest.json')
    if existing is not None and existing != record:
        raise ValueError('Pilot source manifest changed')
    write_json(folder / 'runtime_manifest.json', record)
    return runtime


def load_module(path, name):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def verify_pilot(folder, runtime, expected_config, target, warmup=5000):
    controller = load_module(runtime / 'finalize_rstan.py',
                              'pilot_verification')
    controller.HERE, controller.ROOT, controller.OUTPUT = runtime, ROOT, folder
    summary = read_json(folder / 'summary.json')
    config = read_json(folder / 'configuration.json')
    assert config['adapt_delta'] == target
    assert config['warmup'] == warmup
    for key in ['chains', 'parallel_chains', 'seed',
                'initial_samples',
                'maximum_samples', 'max_treedepth', 'metric',
                'stepsize', 'stepsize_jitter', 'adapt_gamma', 'adapt_kappa',
                'adapt_t0', 'adapt_init_buffer', 'adapt_term_buffer',
                'adapt_window', 'thin', 'threads_per_chain', 'algorithm',
                'init', 'init_radius']:
        assert config[key] == expected_config[key], key
    for key in ['method', 'reference', 'appendix', 'map_seed', 'jacobian',
                'precision_eigenvalue_floor', 'initial_inverse_metric',
                'warmup_adaptation']:
        assert config['preconditioning'][key] == (
            expected_config['preconditioning'][key]), key
    assert file_hash(Path(config['preconditioning']['file'])) == file_hash(
        Path(expected_config['preconditioning']['file']))
    record = controller.verify_saved_run(summary, warmup)
    write_json(folder / 'final_verification.json', record)
    commands = [['Rscript', str(runtime / 'verify_nuts_checkpoints.R')],
        [sys.executable, str(runtime / 'check_posterior_target.py')],
        ['Rscript', str(runtime / 'check_posterior_target.R')]]
    with (folder / 'verification.log').open('a') as log:
        for command in commands:
            subprocess.run(command, cwd=ROOT, env=environment(),
                stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, check=True)
    assert read_json(folder / 'native_checkpoint_verification.json')['passed']
    assert read_json(folder / 'target_validation/target_validation.json')[
        'passed']
    return summary


def summary_row(folder, target):
    import pandas as pd

    config = read_json(folder / 'configuration.json')
    summary = read_json(folder / 'summary.json')
    assessment = summary['convergence']
    nuts = assessment['nuts']
    bfmi = [row['energy_bfmi'] for row in nuts['by_chain']]
    warmup_divergences = 0
    for chain in range(1, 5):
        table = pd.read_csv(folder / 'chains' / f'chain_{chain}/warmup.csv')
        assert len(table) == config['warmup']
        warmup_divergences += int(table['divergent__'].sum())
    return dict(adapt_delta=target, chains=config['chains'],
        seed=config['seed'],
        warmup_per_chain=config['warmup'], retained_per_chain=5000,
        retained_transitions=20000, divergences=nuts['divergences'],
        divergence_rate=nuts['divergences'] / 20000,
        warmup_divergences=warmup_divergences,
        tree_depth_limit_hits=nuts['tree_depth_limit_hits'],
        minimum_energy_bfmi=min(bfmi) if all(x is not None for x in bfmi)
            else None,
        diagnostic_screen_passed=summary['diagnostic_screen_passed'],
        sampler_diagnostics_acceptable=summary[
            'sampler_diagnostics_acceptable'],
        controller_wall_s=summary['controller_wall_s'],
        model_fingerprint=config['model_fingerprint'],
        output=str(folder.relative_to(ROOT)))


def fit_variant(folder, target, warmup, config):
    runtime = prepare_runtime(folder, target, config, warmup)
    controller = load_module(runtime / 'run_rstan_full.py', 'pilot_controller')
    controller.HERE, controller.ROOT, controller.OUTPUT = runtime, ROOT, folder
    resume = (folder / 'configuration.json').exists()
    controller.run(warmup=warmup, seed=0, maximum_samples=5000, resume=resume)
    verify_pilot(folder, runtime, config, target, warmup)


def compare_warmup(wait):
    config, _ = check_main(wait)
    os.environ.update(environment())
    folder = OUTPUT / 'warmup_03000'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit_variant(folder, .995, 3000, config)
        trials = [summary_row(path, .995) for path in (folder, MAIN)]
        short, primary = (row['controller_wall_s'] for row in trials)
        difference = short - primary
        write_json(folder / 'timing_comparison.json',
                   dict(trials=trials, short_minus_primary_wall_s=difference))


def run(wait):
    import pandas as pd

    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    main_config, complete = check_main(wait)
    main_identity = file_hash(HERE / 'input_identity.json')
    write_json(OUTPUT / 'protocol.json', dict(created_utc=now(),
        main_model_fingerprint=main_config['model_fingerprint'],
        offsets=complete['target']['offsets'], targets=TARGETS,
        chains=4, seed=0, warmup_per_chain=5000, retained_per_chain=5000,
        maximum_tree_depth=10, initialization='Shared validated MAP/Hessian',
        metric='dense_e', sequential_jobs=True, retained_extensions=False,
        backend='Validated native Stan bridge',
        main_input_identity_sha256=main_identity,
        old_posterior_states_reused=False))

    os.environ.update(environment())
    rows = []
    for target in TARGETS:
        check_main(False)
        name = f'adapt_delta_{round(target * 100):03d}'
        folder = OUTPUT / name
        fit_variant(folder, target, 5000, main_config)
        rows.append(summary_row(folder, target))
        pd.DataFrame(rows).to_csv(OUTPUT / 'completed_pilots.csv', index=False)
        assert file_hash(HERE / 'input_identity.json') == main_identity
        check_main(False)
        update_status('pilot_complete', adapt_delta=target,
                      divergences=rows[-1]['divergences'])

    rows.append(summary_row(MAIN, .995))
    rows.sort(key=lambda row: row['adapt_delta'])
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / 'summary.csv', index=False)
    write_json(OUTPUT / 'summary.json', dict(complete=True,
        completed_utc=now(), rows=rows,
        historical_rates_reused=False,
        main_inputs_and_LR_reference_unchanged=True,
        pilot_backend_parity_validated=True,
        denominator='20,000 retained NUTS transitions per acceptance target',
        warmup_divergences_reported_separately=True))
    update_status('complete', complete=True,
                  summary=str(OUTPUT / 'summary.csv'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--short-warmup', action='store_true')
    parser.add_argument('--wait-for-main', action='store_true')
    arguments = parser.parse_args()
    if arguments.short_warmup:
        compare_warmup(arguments.wait_for_main)
        return

    try:
        run(arguments.wait_for_main)
    except BaseException as error:
        update_status('failed', complete=False, error=str(error))
        raise


if __name__ == '__main__':
    main()
