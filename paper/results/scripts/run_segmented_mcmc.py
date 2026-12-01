"""Run a country to the diagnostic stopping rule using frozen continuations."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from package._shared.paths import inside_root, target_paths
from package._shared.targets import load_target
from package.mcmc import CheckpointedMCMC, MCMCResult
from package.mcmc.config import (FiniteAdaptationConfig, LaplaceConfig,
                                 LRSOLConfig)
import run_canada as outputs


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def next_target(retained, initial=5000, extension=1000, maximum=10000):
    if retained < initial:
        return initial
    return min(initial + ((retained - initial) // extension + 1)
               * extension, maximum)


def sampling_limit(settings, case):
    maximum = settings['extension']['maximum_samples']
    policy = read_json(case / 'continuation_policy.json', {})
    if not policy:
        return maximum
    if (settings['dataset'] != 'Canada'
            or policy.get('maximum_samples') != 20000
            or policy.get('check_every') != 1000
            or policy.get('preserve_frozen_tuning') is not True):
        raise ValueError('Unsupported continuation policy')
    return policy['maximum_samples']


def archive_completed_prefix(case, summary):
    count = summary['samples_per_chain']
    archive = case / 'continuation_records' / str(count)
    archive.mkdir(parents=True, exist_ok=True)
    names = ['summary.json', 'configuration.json',
             'completion_verification.json', 'protocol_checks.json',
             'convergence_history.json', 'final_verification.json']
    for name in names:
        source, target = case / name, archive / name
        if source.exists() and not target.exists():
            shutil.copy2(source, target)

    if (case / 'posterior').exists() and not (archive / 'posterior').exists():
        (case / 'posterior').rename(archive / 'posterior')
    outputs.write_json(archive / 'archive.json', dict(
        retained_per_chain=count, immutable_segments_preserved=True,
        previous_posterior_preserved=True, continuation_has_no_warmup=True))


def load_prefix(path):
    checkpoint = path / 'checkpoint.npz'
    if not checkpoint.exists():
        metadata = read_json(path / 'metadata.json', {})
        if metadata.get('segment_saved_draws', 0) > 0:
            raise ValueError('Retained production states have no checkpoint')
        return None, None

    with np.load(checkpoint, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata'].item()))
    if not metadata.get('reference_frozen'):
        if (metadata.get('reference_frozen') is not False
                or metadata.get('segment_saved_draws') != 0
                or metadata.get('total_retained_iterations') != 0):
            raise ValueError('A production checkpoint must have frozen tuning')
        return None, metadata
    if metadata['segment_saved_draws'] == 0:
        return None, metadata

    result = MCMCResult.load(path)
    if 'timing' not in result.metadata:
        result.metadata['timing'] = dict(sampling_wall_s=0.,
            sampler_total_s=0., mcmc_compilation_s=0.,
            sampling_compilation_s=0., recovered_partial_timing_unknown=True)
    return result, metadata


def ignore_uncommitted_attempt(attempt, path, retained, resume, metadata):
    record_path = path / 'interruption_recovery.json'
    record = read_json(record_path)
    if record is None:
        checkpoint = path / 'checkpoint.npz'
        reason = ('Unfrozen checkpoint contains no production states'
                  if metadata else 'No production checkpoint was committed')
        record = dict(ignored_attempt=attempt['directory'], reason=reason,
            recorded_utc=datetime.now(timezone.utc).isoformat(),
            discarded_warmup_attempt_preserved=True,
            retained_draws_discarded=0,
            retained_prefix_per_chain=retained,
            new_warmup_required=resume is None,
            checkpoint_sha256=outputs.file_hash(checkpoint)
            if checkpoint.exists() else None)
        outputs.write_json(record_path, record)

    attempt['ignored_uncommitted_attempt'] = record
    outputs.update_status('recovering_interrupted_attempt', **record)


def check_protocol(metadata, settings, case):
    adaptation = FiniteAdaptationConfig(**settings['adaptation'])
    updates = [adaptation.window_size * (i + 1)
               for i in range(adaptation.windows)]
    assert metadata['production_start_iteration'] == adaptation.warmup
    assert metadata['warmup_iterations_this_segment'] == adaptation.warmup
    assert metadata['freeze_iteration'] == (
        adaptation.warmup - adaptation.settle)
    assert [row['iteration'] for row in metadata['adaptation_history']] == (
        updates)
    assert all(row['success'] and row['centered_geometry_preserved']
               and not row['chain_states_changed']
               for row in metadata['adaptation_history'])

    for block, config in [('field', 'lrsol'), ('centered', 'centered')]:
        assert metadata['kernel'][block]['steps'] == settings[config]['steps']
        assert metadata['kernel'][block]['max_total_angle'] == (
            settings[config]['max_total_angle'])

    angles = np.asarray(metadata['frozen_angles'])
    assert len(angles) == settings['run']['chains']
    assert np.all((angles > 0) & (angles <= np.pi / 2 + 1e-12))
    assert np.array_equal(angles, np.broadcast_to(angles[0], angles.shape))
    outputs.write_json(case / 'protocol_checks.json', dict(passed=True,
        chains=settings['run']['chains'], burnin_iterations=adaptation.warmup,
        reference_updates=updates, angle_freeze_iteration=(
            adaptation.warmup - adaptation.settle),
        fixed_settling_iterations=adaptation.settle,
        integration_steps=settings['lrsol']['steps'],
        frozen_angles_degrees=np.rad2deg(angles).tolist(),
        model_fingerprint=metadata['model_fingerprint']))


def check_convergence(result, buffers, settings, timing_unknown):
    extension = settings['extension']
    folder = outputs.CASE / 'convergence' / str(result.samples)
    folder.mkdir(parents=True, exist_ok=True)
    outputs.update_status('checking_convergence',
                           retained_per_chain=result.samples)
    seconds = result.metadata['timing']['sampling_wall_s']
    if timing_unknown:
        result.metadata['timing']['sampling_wall_s'] = np.nan
    try:
        report = result.diagnostics(save_to=folder / 'sampler',
            rhat_limit=extension['rhat_limit'],
            ess_min=extension['ess_bulk_min'])
    finally:
        result.metadata['timing']['sampling_wall_s'] = seconds

    rows = []
    seconds = np.nan if timing_unknown else seconds
    for name, label in [('mesh_mu', 'mu'), ('mesh_logsigma', 'logsigma')]:
        values = buffers[name][:, :result.samples]
        table = outputs.field_diagnostics(values, label, seconds,
                                          chunk_size=32)
        table['finite_draws'] = np.isfinite(values).all(axis=(0, 1))
        table['passed'] &= table.finite_draws & np.isfinite(table.mcse_mean)
        rows.append(table)

    physical = pd.concat(rows, ignore_index=True)
    physical.to_csv(folder / 'field_diagnostics.csv', index=False)
    key = report.table.loc[report.table.parameter.isin(outputs.KEY_NAMES)]
    key.to_csv(folder / 'key_parameter_diagnostics.csv', index=False)
    summary = dict(samples_per_chain=result.samples,
        key_parameters=outputs.diagnostic_summary(key),
        all_sampler_parameters=outputs.diagnostic_summary(report.table),
        physical_fields=outputs.diagnostic_summary(physical, 'passed'),
        thresholds=dict(rhat_strictly_below=extension['rhat_limit'],
            ess_bulk_min=extension['ess_bulk_min'],
            ess_tail_min=extension['ess_tail_min']),
        passed=bool(report.screen['pass'] and physical.passed.all()),
        recovered_partial_timing_unknown=timing_unknown,
        interpretation='Diagnostic screens do not prove convergence.')
    outputs.write_json(folder / 'summary.json', summary)
    for name in ['field_diagnostics.csv', 'key_parameter_diagnostics.csv']:
        (outputs.CASE / name).write_bytes((folder / name).read_bytes())
    return summary


def run_case(dataset, output=None):
    paths = target_paths(ROOT, dataset)
    case = inside_root(output) if output is not None else paths['mcmc']
    model, audit, settings = load_target(dataset)
    return run_target(model, audit, settings, case, paths['source_csv'])


def run_target(model, audit, settings, output, source_csv):
    """Run a prepared target with the recorded segmented sampling policy.

    Parameters
    ----------
    model : package.mcmc.SpatialGEV
        Fixed posterior target shared across all sampling segments.
    audit, settings : dict
        Input provenance and recorded model, sampler, and stopping settings.
    output, source_csv : str or pathlib.Path
        Run directory and annual observations, both inside the project.

    Returns
    -------
    summary : dict
        Final run status, diagnostic screens, and cumulative timing.
    """
    settings = deepcopy(settings)
    dataset = settings['dataset']
    case = inside_root(output)
    source_csv = inside_root(source_csv)
    case.mkdir(parents=True, exist_ok=True)
    lock = (case / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    outputs.CASE = case

    extension = settings['extension']
    maximum = sampling_limit(settings, case)
    chains = settings['run']['chains']
    if not isinstance(chains, int) or chains < 2:
        raise ValueError('Diagnostic screening requires at least two chains')

    initial = settings['run']['samples']
    interval = extension['check_every']
    assert interval == 1000
    if (not isinstance(initial, int) or initial < interval
            or initial % interval or maximum < initial
            or (maximum - initial) % interval):
        raise ValueError('Invalid initial sampling count or extension cap')
    assert extension['rhat_limit'] == 1.01
    assert extension['ess_bulk_min'] == extension['ess_tail_min'] == 400
    settings['source_csv'] = str(source_csv.relative_to(ROOT))
    previous = read_json(case / 'configuration.json')
    if previous is not None and previous != settings:
        raise ValueError('Existing run configuration differs; preserve it')
    previous_audit = read_json(case / 'input_audit.json')
    if previous_audit is not None and previous_audit != audit:
        raise ValueError('Existing run inputs differ; preserve the old run')
    outputs.write_json(case / 'configuration.json', settings)
    outputs.write_json(case / 'input_audit.json', audit)
    complete = read_json(case / 'summary.json', {})
    if complete.get('complete'):
        if (complete['diagnostic_screen_passed']
                or complete['samples_per_chain'] >= maximum):
            return complete
        archive_completed_prefix(case, complete)

    outputs.write_json(case / 'effective_sampling_policy.json', dict(
        initial_samples=initial, check_every=interval, maximum_samples=maximum,
        recorded_initial_maximum_samples=extension['maximum_samples'],
        warmup_excluded_from_sampling_limit=True))

    outputs.update_status('loading_model', dataset=dataset,
        chains=chains, model_dimension=model.dim,
        mesh_vertices=model.n_vertices,
        burnin_iterations=FiniteAdaptationConfig(
            **settings['adaptation']).warmup)
    engine = CheckpointedMCMC(model,
        lrsol=LRSOLConfig(**settings['lrsol']),
        centered=LRSOLConfig(**settings['centered']),
        adaptation=FiniteAdaptationConfig(**settings['adaptation']),
        laplace=LaplaceConfig(**settings['laplace']),
        shared_angles=settings['shared_angles'])
    attempts = read_json(case / 'attempts.json', [])
    buffers, segments = {}, []
    retained, resume, first_metadata = 0, None, None
    timing_unknown = False

    def ingest(result, original):
        nonlocal retained, timing_unknown
        if result.chains != chains:
            raise ValueError('Saved segment has a different chain count')

        start = original['total_retained_iterations'] - result.samples
        if start != retained:
            raise ValueError('Checkpoint prefixes overlap or leave a gap')
        if segments:
            previous = segments[-1].metadata
            assert result.metadata['warmup_iterations_this_segment'] == 0
            for name in ['frozen_reference_digest', 'frozen_angles',
                         'chain_seeds', 'model_fingerprint']:
                assert result.metadata[name] == previous[name]

        outputs.append_draws(result, model, buffers, retained, maximum)
        timing_unknown |= result.metadata['timing'].get(
            'recovered_partial_timing_unknown', False)
        segments.append(result)
        retained += result.samples

    for attempt in attempts:
        path = case / attempt['directory']
        result, original = load_prefix(path)
        if original is None or original.get('reference_frozen') is False:
            ignore_uncommitted_attempt(attempt, path, retained, resume,
                                       original)
            continue
        if original is not None:
            resume = path / 'checkpoint.npz'
            if first_metadata is None:
                first_metadata = deepcopy(original)
        if result is not None:
            ingest(result, original)
    outputs.write_json(case / 'attempts.json', attempts)

    history = read_json(case / 'convergence_history.json', [])
    while True:
        if (segments and retained >= initial
                and (retained - initial) % interval == 0):
            first = SimpleNamespace(metadata=deepcopy(first_metadata))
            first.metadata['timing'] = segments[0].metadata['timing']
            check_protocol(first.metadata, settings, case)
            result = outputs.cumulative_result(buffers, first, segments[-1],
                                                 retained, segments)
            result.metadata['timing']['recovered_partial_timing_unknown'] = (
                timing_unknown)
            summary = check_convergence(result, buffers, settings,
                                         timing_unknown)
            history = [row for row in history
                       if row['samples_per_chain'] != retained] + [summary]
            outputs.write_json(case / 'convergence_history.json', history)
            outputs.update_status('diagnostics_complete',
                retained_per_chain=retained,
                diagnostic_screen_passed=summary['passed'])
            if summary['passed'] or retained >= maximum:
                outputs.update_status('finalizing_outputs',
                                       retained_per_chain=retained)
                result = outputs.finalize_posterior(buffers, first,
                    segments[-1], retained, segments)
                result.metadata['timing'][
                    'recovered_partial_timing_unknown'] = timing_unknown
                outputs.save_outputs(result, buffers, model, history)
                final = dict(complete=True, dataset=dataset, chains=chains,
                    samples_per_chain=retained, retained_per_chain=retained,
                    burnin_iterations=first_metadata[
                        'production_start_iteration'],
                    diagnostic_screen_passed=summary['passed'],
                    maximum_samples=maximum,
                    stopping_reason='diagnostic_screens_passed'
                    if summary['passed'] else 'sampling_cap_reached',
                    convergence=summary, timing=result.metadata['timing'])
                outputs.write_json(case / 'summary.json', final)
                outputs.write_json(case / 'completion_verification.json',
                    dict(complete=True, chains=chains,
                        retained_per_chain=retained,
                        all_sampler_parameters_pass=summary[
                            'all_sampler_parameters']['failed'] == 0,
                        all_physical_fields_pass=summary[
                            'physical_fields']['failed'] == 0,
                        diagnostic_screen_passed=summary['passed'],
                        stopping_reason=final['stopping_reason']))
                outputs.update_status('complete', **final)
                return final

        target = next_target(retained, initial=initial, extension=interval,
                             maximum=maximum)
        name = (f'segments/{retained + 1:05d}_{target:05d}_'
                f'attempt_{len(attempts) + 1:03d}')
        path = case / name
        attempts.append(dict(directory=name, start=retained, target=target,
            started_utc=datetime.now(timezone.utc).isoformat()))
        outputs.write_json(case / 'attempts.json', attempts)
        outputs.update_status('burnin_and_sampling' if resume is None
                              else 'extending_sampling',
            retained_per_chain=retained, target_retained_per_chain=target,
            current_segment=str(path.relative_to(ROOT)))
        result = engine.run(samples=target - retained, chains=chains,
            seed=settings['seed'], output=path,
            chunk_size=settings['run']['chunk_size'],
            resume_from=resume, progress=True)
        if first_metadata is None:
            first_metadata = deepcopy(result.metadata)
        ingest(result, result.metadata)
        resume = path / 'checkpoint.npz'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['UK', 'France', 'Canada'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        run_case(args.dataset, args.output)
    except Exception as error:
        outputs.update_status('failed', error=str(error),
                               traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
