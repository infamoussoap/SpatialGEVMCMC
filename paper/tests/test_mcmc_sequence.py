"""Check diagnostic stopping and frozen-prefix recovery without long fits."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from package._shared.paths import ROOT
import results.scripts.run_segmented_mcmc as runner
import results.scripts.evaluate as evaluation


@pytest.mark.parametrize('retained, target', [(0, 5000), (4750, 5000),
    (5000, 6000), (5250, 6000), (9000, 10000), (10000, 10000)])
def test_next_sampling_target(retained, target):
    assert runner.next_target(retained) == target


@pytest.mark.parametrize('retained, target', [(0, 10000), (7500, 10000),
    (10000, 11000), (19250, 20000), (20000, 20000)])
def test_canada_initial_sampling_target(retained, target):
    assert runner.next_target(retained, initial=10000, maximum=20000) == target


def test_configured_canada_limit(tmp_path):
    settings = dict(dataset='Canada', extension=dict(maximum_samples=20000))
    assert runner.sampling_limit(settings, tmp_path) == 20000


@pytest.mark.parametrize('dataset, initial, pass_at, final_count, maximum', [
    ('UK', 5000, 6000, 6000, 10000),
    ('UK', 5000, None, 10000, 10000),
    ('UK', 5000, 11000, 11000, 20000),
    ('UK', 5000, None, 20000, 20000),
    ('Canada', 10000, 10000, 10000, 20000),
    ('Canada', 10000, 11000, 11000, 20000),
    ('Canada', 10000, None, 20000, 20000)])
@pytest.mark.parametrize('prefix', [0, 2500, 'warmup'])
def test_extension_stopping(tmp_path, monkeypatch, dataset, initial, pass_at,
                            final_count, maximum, prefix):
    interrupted_warmup = prefix == 'warmup'
    prefix = 0 if interrupted_warmup else prefix
    path = ROOT / 'package/_shared/configurations' / f'{dataset}_mcmc.json'
    settings = json.loads(path.read_text())
    settings['run']['samples'] = initial
    model = SimpleNamespace(dim=3, n_vertices=1)
    source = tmp_path / 'data/clean_data' / dataset / 'annual_maxima.csv'
    case = tmp_path / 'results' / dataset / 'mcmc'
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'inside_root', lambda path: Path(path))
    monkeypatch.setattr(runner, 'target_paths',
                        lambda *args: dict(mcmc=case, source_csv=source))
    monkeypatch.setattr(runner, 'load_target',
                        lambda *args: (model, {}, deepcopy(settings)))
    monkeypatch.setattr(runner.outputs, 'CASE', case)
    monkeypatch.setattr(runner, 'sampling_limit', lambda *args: maximum)
    calls, checks = [], []
    adaptation = runner.FiniteAdaptationConfig(**settings['adaptation'])

    def metadata(start, samples):
        return dict(total_retained_iterations=start + samples,
            reference_frozen=True, segment_saved_draws=samples,
            warmup_iterations_this_segment=adaptation.warmup if not start
            else 0, production_start_iteration=adaptation.warmup,
            freeze_iteration=adaptation.warmup - adaptation.settle,
            frozen_reference_digest='same', frozen_angles=[[1., .3]] * 5,
            chain_seeds=list(range(5)), model_fingerprint='same',
            adaptation_history=[dict(
                iteration=adaptation.window_size * (i + 1), success=True,
                centered_geometry_preserved=True, chain_states_changed=False)
                for i in range(adaptation.windows)],
            kernel=dict(field=settings['lrsol'],
                         centered=settings['centered']),
            timing=dict(sampling_wall_s=1., sampler_total_s=1.,
                mcmc_compilation_s=0., sampling_compilation_s=0.))

    if prefix or interrupted_warmup:
        case.mkdir(parents=True)
        attempt = dict(directory='segments/partial_initial')
        (case / 'attempts.json').write_text(json.dumps([attempt]))
        prior = metadata(0, prefix)
        if interrupted_warmup:
            prior['reference_frozen'] = False
            original = case / attempt['directory']
            original.mkdir(parents=True)
            (original / 'checkpoint.npz').write_bytes(b'original warmup state')
        result = (SimpleNamespace(samples=prefix, chains=5, metadata=prior)
                  if prefix else None)
        monkeypatch.setattr(runner, 'load_prefix',
                            lambda path: (result, deepcopy(prior)))

    class Engine:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, samples, output, resume_from, **kwargs):
            start = prefix + sum(row['samples'] for row in calls)
            calls.append(dict(samples=samples, resume=resume_from))
            return SimpleNamespace(samples=samples, chains=5,
                metadata=metadata(start, samples), output=output)

    def cumulative(buffers, first, latest, samples, segments):
        return SimpleNamespace(samples=samples,
                               metadata=deepcopy(first.metadata))

    def convergence(result, *args):
        checks.append(result.samples)
        passed = result.samples == pass_at
        return dict(samples_per_chain=result.samples, passed=passed,
            all_sampler_parameters=dict(failed=0 if passed else 1),
            physical_fields=dict(failed=0 if passed else 1))

    monkeypatch.setattr(runner, 'CheckpointedMCMC', Engine)
    monkeypatch.setattr(runner.outputs, 'append_draws', lambda *args: None)
    monkeypatch.setattr(runner.outputs, 'cumulative_result', cumulative)
    monkeypatch.setattr(runner.outputs, 'finalize_posterior',
        lambda buffers, first, latest, count, segments:
        cumulative(buffers, first, latest, count, segments))
    monkeypatch.setattr(runner.outputs, 'save_outputs', lambda *args: None)
    monkeypatch.setattr(runner, 'check_convergence', convergence)
    final = runner.run_case(dataset)

    assert final['samples_per_chain'] == final_count
    assert final['diagnostic_screen_passed'] == (pass_at is not None)
    assert checks == list(range(initial, final_count + 1, 1000))
    assert [row['samples'] for row in calls] == (
        [initial - prefix] + [1000] * ((final_count - initial) // 1000))
    assert (calls[0]['resume'] is None) == (prefix == 0)
    policy = json.loads((case / 'effective_sampling_policy.json').read_text())
    assert policy['initial_samples'] == initial
    assert policy['maximum_samples'] == maximum
    assert all(row['resume'] is not None for row in calls[1:])
    if interrupted_warmup:
        original = case / 'segments/partial_initial'
        recovery = json.loads((original / 'interruption_recovery.json')
                               .read_text())
        assert recovery['new_warmup_required']
        assert recovery['retained_draws_discarded'] == 0
        assert (original / 'checkpoint.npz').read_bytes() == (
            b'original warmup state')
        attempts = json.loads((case / 'attempts.json').read_text())
        assert attempts[0]['ignored_uncommitted_attempt'] == recovery


def test_partial_prefix_uses_checkpoint_count(tmp_path):
    metadata = dict(reference_frozen=True, segment_saved_draws=2,
        total_retained_iterations=5002, complete=False, extra_array_names=[])
    theta = np.ones((5, 3, 4))
    names = runner.outputs.ARRAY_NAMES
    for name in names:
        np.save(tmp_path / (name + '.npy'), theta)
    np.savez_compressed(tmp_path / 'checkpoint.npz',
        metadata=np.asarray(json.dumps(metadata)), theta=np.ones((5, 4)))
    result, saved = runner.load_prefix(tmp_path)

    assert result.samples == 2
    assert saved['total_retained_iterations'] == 5002
    assert result.metadata['timing']['recovered_partial_timing_unknown']
    assert not saved['complete']


def test_unfrozen_zero_prefix_restarts_warmup(tmp_path):
    metadata = dict(reference_frozen=False, segment_saved_draws=0,
                     total_retained_iterations=0, complete=False)
    checkpoint = tmp_path / 'checkpoint.npz'
    np.savez_compressed(checkpoint,
                        metadata=np.asarray(json.dumps(metadata)))
    original = checkpoint.read_bytes()
    result, saved = runner.load_prefix(tmp_path)

    assert result is None
    assert saved == metadata
    assert checkpoint.read_bytes() == original


@pytest.mark.parametrize('segment, total', [(1, 1), (0, 5000), (1, 0)])
def test_unfrozen_production_checkpoint_rejected(tmp_path, segment, total):
    metadata = dict(reference_frozen=False, segment_saved_draws=segment,
                     total_retained_iterations=total)
    np.savez_compressed(tmp_path / 'checkpoint.npz',
                        metadata=np.asarray(json.dumps(metadata)))
    with pytest.raises(ValueError, match='production checkpoint'):
        runner.load_prefix(tmp_path)


def test_committed_draws_without_checkpoint_rejected(tmp_path):
    (tmp_path / 'metadata.json').write_text(json.dumps(
        dict(segment_saved_draws=250, reference_frozen=True)))
    with pytest.raises(ValueError, match='production states have no'):
        runner.load_prefix(tmp_path)


def test_authorized_canada_limit(tmp_path):
    settings = dict(dataset='Canada', extension=dict(maximum_samples=10000))
    assert runner.sampling_limit(settings, tmp_path) == 10000
    policy = dict(maximum_samples=20000, check_every=1000,
                  preserve_frozen_tuning=True)
    path = tmp_path / 'continuation_policy.json'
    path.write_text(json.dumps(policy))
    assert runner.sampling_limit(settings, tmp_path) == 20000
    assert runner.next_target(10000, maximum=20000) == 11000
    assert runner.next_target(19000, maximum=20000) == 20000
    assert runner.next_target(20000, maximum=20000) == 20000

    settings['dataset'] = 'UK'
    with pytest.raises(ValueError, match='Unsupported continuation'):
        runner.sampling_limit(settings, tmp_path)


def test_completed_prefix_archive(tmp_path):
    folder = tmp_path / 'posterior'
    folder.mkdir()
    (folder / 'draws').write_bytes(b'preserve these draws')
    segment = tmp_path / 'segments'
    segment.mkdir()
    (segment / 'checkpoint').write_bytes(b'keep the checkpoint')
    (tmp_path / 'summary.json').write_text('{"complete": true}')
    runner.archive_completed_prefix(tmp_path, dict(samples_per_chain=10000))
    archive = tmp_path / 'continuation_records/10000'

    assert (archive / 'posterior/draws').read_bytes() == (
        b'preserve these draws')
    assert (segment / 'checkpoint').read_bytes() == b'keep the checkpoint'
    assert (archive / 'summary.json').exists()


def test_continuation_status_is_running(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.outputs, 'CASE', tmp_path)
    path = tmp_path / 'status.json'
    path.write_text(json.dumps(dict(phase='complete', complete=True,
                                    stopping_reason='sampling_cap_reached')))
    runner.outputs.update_status('extending_sampling',
                                  retained_per_chain=10000)
    status = json.loads(path.read_text())

    assert status['phase'] == 'extending_sampling'
    assert not status['complete']
    assert 'stopping_reason' not in status


def test_regional_maximum_ties_share_credit():
    values = np.array([[1., 1., 0.], [0., 2., 2.], [3., 1., 3.]])
    masks = [np.array([True, True, True]), np.array([False, True, True])]
    average, maximum, counts, ties = evaluation.regional_draws(values, masks)

    np.testing.assert_allclose(average[:, 0], [2 / 3, 4 / 3, 7 / 3])
    np.testing.assert_array_equal(maximum, [[1., 1.], [2., 2.], [3., 3.]])
    np.testing.assert_allclose(counts, [[1., 0.], [1., 1.5], [1., 1.5]])
    np.testing.assert_array_equal(ties, [3, 1])
    np.testing.assert_allclose(counts.sum(axis=0), values.shape[0])


def test_unique_regional_maxima_keep_counts():
    values = np.array([[1., 2.], [2., 1.]])
    result = evaluation.regional_draws(values, [np.array([True, True])])
    np.testing.assert_array_equal(result[2][:, 0], [1., 1.])
    np.testing.assert_array_equal(result[3], [0])
