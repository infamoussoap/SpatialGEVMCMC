"""Verify a completed NUTS run and regenerate its posterior comparison."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / 'rstan_full'
os.environ['MPLCONFIGDIR'] = str(OUTPUT / '.cache/matplotlib')
sys.path.insert(0, str(ROOT))

import numpy as np

from nuts_comparison.assess_rstan import load_chains


def read_json(path):
    return json.loads(Path(path).read_text())


def write_status(phase, **values):
    record = dict(phase=phase, pid=os.getpid(), **values)
    path = OUTPUT / 'postprocess_status.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
    print(json.dumps(record), flush=True)


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_saved_run(summary, warmup=5000):
    config = read_json(OUTPUT / 'configuration.json')
    for name, expected in config['source_sha256'].items():
        if file_hash(HERE / name) != expected:
            raise ValueError('Run source changed: ' + name)
    identity = read_json(HERE / 'input_identity.json')
    for name, expected in identity['protected_sha256'].items():
        if file_hash(HERE / name) != expected:
            raise ValueError('Protected sampler/input file changed: ' + name)
    from nuts_comparison.model import load_model

    model = load_model()
    if config['model_fingerprint'] != model.fingerprint:
        raise ValueError('The sampled model differs from current inputs')
    if identity['model_fingerprint'] != model.fingerprint:
        raise ValueError('The frozen refit target differs from current')
    if (config['warmup'] != warmup or config['maximum_samples'] != 5000
            or summary['retained_per_chain'] != 5000):
        raise ValueError(f'Expected {warmup} warmup and 5000 retained')

    manifest = read_json(OUTPUT / 'draw_manifest.json')
    tables, hashes = load_chains(manifest, OUTPUT)
    if hashes != summary['convergence']['source_csv_sha256']:
        raise ValueError('Raw CSV hashes differ from the assessment')
    names = [f'z_mu[{i}]' for i in range(1, 101)]
    names += [f'z_logsigma[{i}]' for i in range(1, 101)]
    names += ['zeta'] + [f'log_hyper[{i}]' for i in range(1, 5)]
    theta = np.stack([table[names].to_numpy() for table in tables])
    posterior = OUTPUT / 'posterior'
    np.testing.assert_array_equal(theta, np.load(posterior / 'theta.npy'))
    lp = np.stack([table.lp__.to_numpy() for table in tables])
    np.testing.assert_array_equal(lp, np.load(posterior / 'log_posterior.npy'))
    shapes = {}
    for name in ('theta', 'log_posterior', 'hyper_samples', 'xi_samples',
                 'mesh_mu', 'mesh_logsigma'):
        value = np.load(posterior / (name + '.npy'), mmap_mode='r')
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite saved states: ' + name)
        shapes[name] = list(value.shape)

    initializations = [read_json(
        OUTPUT / 'chains' / f'chain_{i}/initialization.json')
        for i in range(1, 5)]
    if not all(row['passed'] and row['adapt_delta'] == config['adapt_delta']
               for row in initializations):
        raise ValueError('Native adaptation target differs from configuration')
    if config['preconditioning']['method'] == 'map_identity':
        if not all(row['initial_inverse_metric_is_identity']
                   and row['maximum_initial_map_difference'] == 0
                   and row['maximum_initial_metric_difference'] == 0
                   and not row['inverse_metric_from_map_hessian']
                   for row in initializations):
            raise ValueError('MAP/identity initialization differs from setup')
    elif config['preconditioning']['method'] == 'nuts_from_map':
        if not all(row['inverse_metric_from_map_hessian']
                   and not row['initial_inverse_metric_is_identity']
                   and row['maximum_initial_map_difference'] == 0
                   and row['maximum_initial_metric_difference'] == 0
                   for row in initializations):
            raise ValueError('MAP/Hessian initialization differs from setup')

    return dict(passed=True, source_hashes_match=True,
        adapt_delta=config['adapt_delta'],
        protected_lr_sol_results_and_inputs_unchanged=True,
        csv_hashes_match_assessment=True,
        theta_and_lp_match_saved_csv_exactly=True, arrays=shapes,
        chains=summary['chains'],
        retained_per_chain=summary['retained_per_chain'],
        all_chains_map_initialization_verified=True, new_mcmc_sampling=False)


def main():
    write_status('waiting_for_completed_sampling', complete=False)
    while not (OUTPUT / 'summary.json').exists():
        if (OUTPUT / 'STOP.json').exists():
            raise RuntimeError('Sampling controller failed or stopped')
        time.sleep(10)

    summary = read_json(OUTPUT / 'summary.json')
    if not summary.get('complete'):
        raise RuntimeError('Incomplete sampling summary')
    write_status('verifying_saved_draws', complete=False)
    verification = verify_saved_run(summary)
    (OUTPUT / 'final_verification.json').write_text(
        json.dumps(verification, indent=2, allow_nan=False) + '\n')
    subprocess.run(['Rscript', str(HERE / 'verify_nuts_checkpoints.R')],
                   cwd=ROOT, check=True)

    write_status('regenerating_posterior_comparison', complete=False)
    commands = [[sys.executable, str(HERE / 'check_posterior_target.py')],
                ['Rscript', str(HERE / 'check_posterior_target.R')]]
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)

    for script in ('compare_posteriors.py', 'report_comparison.py',
                   'write_comparison_markdown.py'):
        subprocess.run([sys.executable, str(HERE / script)],
                       cwd=ROOT, check=True)

    # Render the exported figure for the same visual QA path as its PNG.
    subprocess.run(['pdftoppm', '-f', '1', '-singlefile', '-scale-to', '1800',
        '-png', str(HERE / 'comparison/posterior_agreement.pdf'),
        str(HERE / 'comparison/posterior_agreement_pdf_check')],
        cwd=ROOT, check=True)
    write_status('complete', complete=True,
        report=str(HERE / 'comparison/report.html'),
        markdown_report=str(HERE / 'comparison/report.md'),
        conclusions=read_json(HERE / 'comparison/conclusions.json'))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_status('failed', complete=False, error=str(error),
                     traceback=traceback.format_exc())
        raise
