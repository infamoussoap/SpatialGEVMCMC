"""Check the copied inputs, package mathematics, and local path contract."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as ss

from package.mcmc import (ObservationData, PCPrior, SpatialGEV, TriMesh,
                           XiConfig)
from package.l_mq import CenteredGEV
from package.l_mq.sparse import SparseFactor
from package.l_mq_tmc import contract_third_shift
from package._shared.paths import ROOT, inside_root, target_paths
from package._shared.preprocessing import load_rules


@pytest.mark.parametrize('dataset', ['UK', 'France', 'Canada'])
def test_frozen_inputs(dataset):
    paths = target_paths(ROOT, dataset)
    expected = json.loads((ROOT / 'data/input_manifest.json').read_text())
    expected = expected[dataset]
    key = ('src_id' if dataset == 'UK' else 'station_id'
           if dataset == 'France' else 'fixed_station_id')
    stations = pd.read_csv(paths['stations'], dtype={key: str})
    annual = pd.read_csv(paths['source_csv'], dtype={key: str})
    annual = annual.loc[annual[key].isin(stations[key])]
    counts = annual.groupby(key).year.nunique().reindex(stations[key])
    column = 'n_years' if dataset == 'France' else 'n_observations'
    np.testing.assert_array_equal(counts, stations[column])
    assert len(stations) == expected['stations']
    assert len(annual) == expected['observed_maxima']
    assert not annual.duplicated([key, 'year']).any()
    rules = load_rules()
    assert expected['selection'] == rules
    assert counts.ge(rules['minimum_accepted_years']).all()
    assert annual.year.between(rules['first_year'], rules['last_year']).all()
    assert (annual.n_valid_daily / annual.expected_days).ge(
        rules['minimum_valid_day_fraction']).all()
    assert set(annual[key]) == set(stations[key])
    folder = paths['source_csv'].parent
    assert {path.name for path in folder.iterdir()} == {
        'annual_maxima.csv', 'stations.csv', 'selection.json'}
    assert (folder / 'stations.csv').read_bytes() == (
        paths['stations'].read_bytes())

    for name, hash_key in [('mesh', 'mesh_sha256'),
                           ('stations', 'stations_sha256'),
                           ('source_csv', 'source_csv_sha256')]:
        with paths[name].open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert digest == expected[hash_key]


def test_canada_runner_loads_current_inputs(tmp_path, monkeypatch):
    import results.scripts.run_canada as runner

    monkeypatch.setattr(runner, 'CASE', tmp_path)
    path = ROOT / 'package/_shared/configurations/Canada_mcmc.json'
    settings = json.loads(path.read_text())
    source = target_paths(ROOT, 'Canada')['source_csv']
    settings['source_csv'] = str(source.relative_to(ROOT))
    model = runner.load_model(settings)
    expected = json.loads((ROOT / 'data/input_manifest.json').read_text())

    assert model.n_stations == expected['Canada']['stations']
    audit = json.loads((tmp_path / 'input_audit.json').read_text())
    assert audit['excluded_station_years'] == (
        expected['Canada']['excluded_station_years'])


def test_no_external_project_imports():
    forbidden = {'lrsol_asis_gev', 'lrsol_gev', 'JAXSpatialGEV',
                 'ARVBCSpatialGEV', 'VBCSpatialGEV', 'JointVBCSparialGEB',
                 'ImportanceIntegratedNestedLaplace', 'Experiments',
                 'France_temperature'}
    folders = ['package', 'results/scripts', 'data/scripts', 'mesh/scripts']
    for folder in folders:
        for path in (ROOT / folder).rglob('*.py'):
            text = path.read_text()
            assert '/Users/' not in text
            assert '/private/tmp/' not in text
            for node in ast.walk(ast.parse(text)):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [name.name for name in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module or '']

                assert not {name.split('.')[0] for name in modules} & forbidden


def test_paths_reject_escape():
    with pytest.raises(ValueError):
        inside_root(Path(ROOT.anchor))

    assert inside_root('results') == ROOT / 'results'
    assert all(
        not path.is_symlink() or path.resolve().is_relative_to(ROOT)
        for path in ROOT.rglob('*'))


def test_centered_posterior_identity():
    mesh = TriMesh.from_grid(np.linspace(0, 3, 3), np.linspace(0, 3, 3))
    xy = np.array([[.4, .8], [1.3, 2.1], [2.6, 1.1]])
    y = np.array([[10., 12., 14., 11.], [11., 13., 12., 15.],
                  [12., 14., 16., 13.]])
    data = ObservationData.from_matrix(y, xy)
    model = SpatialGEV(data, mesh=mesh, mu_intercept=10.,
        logsigma_intercept=np.log(2), mu_prior=PCPrior(3., .5, 2., .5),
        logsigma_prior=PCPrior(3., .5, .3, .5), xi=XiConfig())
    centered = CenteredGEV(model)
    w, theta = centered.initial_state()
    prepared = centered.precisions(theta)
    q = centered.noncentered_state(w, theta)
    jacobian = .5 * sum(factor.logdet for factor in prepared[2])
    reference = -float(model.logtarget(q)) - jacobian
    np.testing.assert_allclose(centered.joint_nll(w, theta, prepared),
                               reference, rtol=1e-12, atol=2e-10)
    np.testing.assert_allclose(model.B @ mesh.vertices, xy, atol=1e-12)


def test_sparse_third_order_contraction():
    rng = np.random.default_rng(0)
    B = ss.csr_matrix([[.3, .7], [.8, .2], [.4, .6]])
    X = rng.normal(size=(4, 4))
    H = X @ X.T + np.eye(4)
    inverse = np.linalg.inv(H)
    design = np.block([[B.toarray(), np.zeros((3, 2))],
                       [np.zeros((3, 2)), B.toarray()]])
    projected = design @ inverse @ design.T
    covariance = np.empty((3, 2, 2))
    for a in range(2):
        for b in range(2):
            covariance[:, a, b] = np.diag(projected[a*3:(a+1)*3,
                                                       b*3:(b+1)*3])

    third = rng.normal(size=(3, 2, 2, 2))
    force = np.zeros(4)
    for station in range(3):
        for a in range(2):
            value = sum(third[station, a, b, c] * covariance[station, b, c]
                        for b in range(2) for c in range(2))
            force[a*2:(a+1)*2] += B.toarray()[station] * value

    expected = -.5 * np.linalg.solve(H, force)
    actual = contract_third_shift(B, covariance, third,
                                   SparseFactor(ss.csc_matrix(H)))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
