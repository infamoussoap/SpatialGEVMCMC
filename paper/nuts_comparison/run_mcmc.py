"""Run the UK MCMC protocol with four chains on the Edinburgh target."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / 'mcmc'
STARTED = time.perf_counter()
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '2'

os.environ['JAX_ENABLE_X64'] = 'true'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(OUTPUT / '.cache/matplotlib')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'results/scripts'))

import numpy as np

from nuts_comparison.model import load_model
from package.mcmc import MCMCResult
from run_segmented_mcmc import run_target
import run_canada as outputs


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    setup_started = time.perf_counter()
    source = ROOT / 'package/_shared/configurations/UK_mcmc.json'
    settings = json.loads(source.read_text())
    source_chains = settings['run']['chains']
    settings['run']['chains'] = 4
    local = json.loads((HERE / 'configuration.json').read_text())
    for name in ('model', 'xi', 'seed'):
        if local[name] != settings[name]:
            raise ValueError('The local target differs from UK settings')

    model = load_model()
    verification_path = OUTPUT / 'final_verification.json'
    if verification_path.exists():
        verification = json.loads(verification_path.read_text())
        if (verification.get('complete')
                and verification['model_fingerprint'] == model.fingerprint):
            print(json.dumps(verification, indent=2), flush=True)
            return

    metadata = json.loads((HERE / 'metadata.json').read_text())
    if (model.n_vertices != metadata['mesh_vertices']
            or model.n_stations != metadata['observations']['stations']
            or len(model.data.values) != metadata['observations'][
                'observed_maxima']):
        raise ValueError('The local input dimensions changed')

    paths = ['mesh.npz', 'data.npz', 'stations.csv', 'station_matrix.npz',
             'annual_maxima.csv', 'configuration.json', 'metadata.json']
    hashes = {name: file_hash(HERE / name) for name in paths}
    selection = metadata['input_selection']
    audit = dict(dataset='UK', region='Edinburgh',
        mesh_vertices=model.n_vertices, model_dimension=model.dim,
        model_fingerprint=model.fingerprint,
        source_csv='nuts_comparison/annual_maxima.csv',
        source_csv_sha256=hashes['annual_maxima.csv'],
        mesh_sha256=hashes['mesh.npz'],
        stations_sha256=hashes['stations.csv'],
        source_sha256=hashes, excluded_station_years=[],
        selection={name: selection[name] for name in (
            'first_year', 'last_year', 'minimum_valid_day_fraction',
            'minimum_accepted_years')}, **model.data.audit())

    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs.CASE = OUTPUT
    outputs.write_json(OUTPUT / 'setup_match.json', dict(
        source_configuration=str(source.relative_to(ROOT)),
        source_configuration_sha256=file_hash(source),
        model_and_sampler_settings_match_UK_except_chains=True,
        settings_overrides={'run.chains': 4}, source_chains=source_chains,
        input_scope='Edinburgh subset; UK priors and fixed offsets retained',
        chains=settings['run']['chains'], seed=settings['seed'],
        warmup_iterations=3000, initial_samples_per_chain=5000,
        extension=settings['extension'],
        engine='package.mcmc.CheckpointedMCMC',
        computation_threads=2, model_fingerprint=model.fingerprint))
    setup_s = time.perf_counter() - setup_started

    try:
        summary = run_target(model, audit, settings, OUTPUT,
                              HERE / 'annual_maxima.csv')
        result = MCMCResult.load(OUTPUT / 'posterior')
        if (result.chains != settings['run']['chains']
                or result.samples != summary['samples_per_chain']
                or result.metadata['model_fingerprint'] != model.fingerprint
                or not result.metadata['complete']):
            raise ValueError('The saved posterior failed final verification')

        if not np.isfinite(result.log_posterior).all():
            raise ValueError('Nonfinite retained posterior density')

        verification = dict(complete=True, target='Edinburgh UK subset',
            model_fingerprint=model.fingerprint,
            saved_draws_per_chain=result.samples, chains=result.chains,
            total_retained_draws=result.samples * result.chains,
            all_retained_log_densities_finite=True,
            diagnostic_screen_passed=summary['diagnostic_screen_passed'],
            stopping_reason=summary['stopping_reason'],
            input_and_model_setup_s=setup_s,
            whole_job_elapsed_s=time.perf_counter() - STARTED,
            sampler_timing=summary['timing'])
        outputs.write_json(OUTPUT / 'final_verification.json', verification)
        print(json.dumps(verification, indent=2), flush=True)
    except Exception as error:
        outputs.update_status('failed', error=str(error),
                               traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
