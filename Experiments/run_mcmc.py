"""Fit median-reference LR-SOL ASIS with six steps and 90-degree caps."""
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

from common import (analyze, load_model, settings_for, snapshot_sources,
                    write_json)
from lrsol_asis_gev import MCMCResult
from paths import mcmc_case


def run_case(dataset, case=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args()
    case = mcmc_case(dataset) if case is None else Path(case)
    settings = settings_for(dataset)
    started = time.perf_counter()
    model, audit = load_model(dataset, settings)
    configuration = case / 'configuration.json'
    if configuration.exists():
        if json.loads(configuration.read_text()) != settings:
            raise ValueError('Saved run settings differ; preserve its output '
                             'before starting a different experiment')
    if args.check_inputs:
        print(json.dumps(audit, indent=2), flush=True)
        return
    posterior = case / 'posterior'
    if (posterior / 'metadata.json').exists():
        result = MCMCResult.load(posterior)
        if not result.metadata['complete']:
            raise RuntimeError('Incomplete run; inspect its checkpoint')
        audit = json.loads((case / 'input_audit.json').read_text())
        analyze(case, model, result, audit)
        return
    if args.analyze_only:
        raise FileNotFoundError(f'No completed MCMC draws in {posterior}')
    if posterior.exists() and any(posterior.iterdir()):
        raise FileExistsError('Partial posterior exists; preserve it first')

    case.mkdir(parents=True, exist_ok=True)
    audit['implementation_package'] = 'lrsol_asis_gev'
    write_json(configuration, settings)
    write_json(case / 'input_audit.json', audit)
    snapshot_sources(case)
    print(f'{dataset}: {model.n_stations} stations; 5 chains; '
          '3000 burn-in; 5000 retained; six steps; 90-degree caps',
          flush=True)
    result = model.sample(
        **settings['run'], seed=settings['seed'], output=posterior,
        lrsol=settings['lrsol'], centered=settings['centered'],
        adaptation=settings['adaptation'], laplace=settings['laplace'],
        shared_angles=settings['shared_angles'])
    metadata = result.metadata
    history = metadata['adaptation_history']
    assert result.chains == 5 and result.samples == 5000
    assert metadata['complete']
    assert metadata['production_start_iteration'] == 3000
    assert metadata['freeze_iteration'] == 2500
    assert [row['iteration'] for row in history] == [1000, 2000]
    assert all(row['success'] and row['centered_geometry_preserved']
               for row in history)
    assert all(not row['chain_states_changed'] for row in history)
    assert all(row['field_reference']['conditioning_values_fixed']
               for row in history)
    assert history[-1]['reference_digest'] == (
        metadata['frozen_reference_digest'])
    for block in ('field', 'centered'):
        assert metadata['kernel'][block]['steps'] == 6
        assert np.isclose(metadata['kernel'][block]['max_total_angle'],
                           np.pi / 2, rtol=0, atol=1e-15)
    angles = np.asarray(metadata['frozen_angles'])
    assert np.all((angles > 0) & (angles <= np.pi / 2 + 1e-12))
    write_json(case / 'protocol_checks.json', dict(
        passed=True, model_fingerprint=model.fingerprint,
        implementation_package='lrsol_asis_gev',
        fresh_initial_laplace_fit=True, burnin_iterations=3000, chains=5,
        retained_draws_per_chain=5000,
        max_total_rotation_degrees=dict(field=90, centered=90),
        integration_steps=dict(field=6, centered=6),
        reference_updates=[1000, 2000], reference_fixed_from_iteration=2000,
        angles_fixed_from_iteration=2500, fixed_settling_iterations=500,
        median_field_conditioning_fixed=True,
        centered_geometry_preserved_at_each_update=True,
        frozen_angles_degrees=np.rad2deg(angles).tolist(),
        elapsed_fit_s=time.perf_counter() - started))
    analyze(case, model, result, audit)


if __name__ == '__main__':
    dataset = sys.argv.pop(1)
    run_case(dataset)
