"""Check the national reproduction sequence without running the samplers."""
import json
import sys

import pytest

import results.scripts.run_experiments as workflow


def test_subset_preserves_order(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, 'argv', ['run', '--countries', 'UK', 'Canada'])
    monkeypatch.setattr(workflow, 'run_script',
                        lambda *args: calls.append(args))
    monkeypatch.setattr(workflow, 'check_offsets', lambda country: None)

    workflow.main()

    assert calls == [
        ('data/scripts/fit_pooled_offsets.py', '--datasets', 'UK', 'Canada'),
        ('results/scripts/run_national.py', 'UK'),
        ('results/scripts/run_national.py', 'Canada')]


def test_offset_mismatch(tmp_path, monkeypatch):
    pooled = tmp_path / 'data/provenance/pooled_gev'
    pooled.mkdir(parents=True)
    offsets = dict(mu_intercept=10., logsigma_intercept=.5)
    pooled_record = dict(candidate_offsets=offsets)
    (pooled / 'UK.json').write_text(json.dumps(pooled_record))

    folder = tmp_path / 'package/_shared/configurations'
    folder.mkdir(parents=True)
    for method in ['l_mq', 'mcmc']:
        path = folder / f'UK_{method}.json'
        path.write_text(json.dumps(dict(model=offsets)))
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    workflow.check_offsets('UK')

    (folder / 'UK_l_mq.json').write_text(json.dumps(dict(
        model=dict(mu_intercept=0., logsigma_intercept=.5))))
    with pytest.raises(ValueError, match='l_mq differs'):
        workflow.check_offsets('UK')
