"""Prevent saved Gaussian arrays from being attached to another target."""
import json
from types import SimpleNamespace

import pytest

from package._shared import targets


@pytest.mark.parametrize('saved', ['old_target', None])
def test_stale_target_rejected_before_array_loading(tmp_path, monkeypatch,
                                                  saved):
    folder = tmp_path / 'l_mq'
    folder.mkdir()
    report = {} if saved is None else {'model_fingerprint': saved}
    (folder / 'baseline_report.json').write_text(json.dumps(report))
    model = SimpleNamespace(fingerprint='new_target')
    monkeypatch.setattr(targets, 'load_target',
                        lambda *args: (model, {}, {}))
    monkeypatch.setattr(targets, 'target_paths',
                        lambda *args: {'case': tmp_path})

    with pytest.raises(ValueError, match='different model fingerprint'):
        targets.load_saved_fit('UK')


def test_matching_target_reaches_array_loading(tmp_path, monkeypatch):
    folder = tmp_path / 'l_mq'
    folder.mkdir()
    report = {'model_fingerprint': 'same_target'}
    (folder / 'baseline_report.json').write_text(json.dumps(report))
    model = SimpleNamespace(fingerprint='same_target')
    monkeypatch.setattr(targets, 'load_target',
                        lambda *args: (model, {}, {}))
    monkeypatch.setattr(targets, 'target_paths',
                        lambda *args: {'case': tmp_path})

    with pytest.raises(FileNotFoundError, match='baseline_mq.npz'):
        targets.load_saved_fit('UK')
