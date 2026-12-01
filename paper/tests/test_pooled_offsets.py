"""Check pooled-fit cache identity is independent of spatial offsets."""
from types import SimpleNamespace
import json

import numpy as np
import pytest


@pytest.fixture
def cached_pooled_fit(tmp_path, monkeypatch):
    from data.scripts import fit_pooled_offsets as module

    monkeypatch.setattr(module, 'ROOT', tmp_path)
    helper = tmp_path / "helper.py"
    helper.write_text("# pooled fitting implementation\n")
    names = ["values.csv", "mesh.npz", "stations.csv"]
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    config = tmp_path / "package/_shared/configurations"
    config.mkdir(parents=True)
    for method in ["mcmc", "l_mq"]:
        (config / f"UK_{method}.json").write_text("{}")
    paths = dict(source_csv=tmp_path / names[0], mesh=tmp_path / names[1],
                 stations=tmp_path / names[2])
    monkeypatch.setattr(module, "target_paths", lambda *args: paths)
    data = SimpleNamespace(values=np.array([1., 2., 3., 4.]),
        station_index=np.array([0, 0, 1, 1]), station_ids=["a", "b"])
    model = SimpleNamespace(data=data, intercepts=(999., -4.),
                            fingerprint="new spatial target")
    monkeypatch.setattr(module, "load_target", lambda *args:
                        (model, {}, {}))
    old = dict(provenance=dict(
        selected_values_sha256=module.array_hash(data.values),
        selected_station_index_sha256=module.array_hash(data.station_index),
        selected_station_ids_sha256=module.hashlib.sha256(json.dumps(
            data.station_ids).encode()).hexdigest(),
        source_csv_sha256=module.file_hash(paths["source_csv"]),
        original_model_fingerprint="old spatial target", old_offsets=[0, 0]),
        software=dict(fitter_sha256=module.file_hash(helper)),
        specification=dict(shape_search_bounds=[-.95, 2.],
            shape_start_values=[-.3, 0., .2], weighting=
            "Each retained observed station-year has weight one"))
    output = tmp_path / "pooled"
    output.mkdir()
    (output / "UK.json").write_text(json.dumps(old))
    return module, model, helper, output, old


def test_pooled_fit_reuse_after_spatial_offsets_change(cached_pooled_fit):
    module, model, helper, output, old = cached_pooled_fit
    result = module.fit_country("UK", None, helper, output)
    assert result == old


def test_pooled_fit_rejects_changed_observations(cached_pooled_fit):
    module, model, helper, output, old = cached_pooled_fit
    model.data.values[0] += .5
    with pytest.raises(ValueError, match="different inputs"):
        module.fit_country("UK", None, helper, output)


def test_pooled_fit_rejects_changed_likelihood_code(cached_pooled_fit):
    module, model, helper, output, old = cached_pooled_fit
    helper.write_text("# different pooled fitting implementation\n")
    with pytest.raises(ValueError, match="different inputs"):
        module.fit_country("UK", None, helper, output)
