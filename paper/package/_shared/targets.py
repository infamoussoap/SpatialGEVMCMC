"""Load selected observations, fixed meshes, model settings, and saved fits."""
import hashlib
import json

import numpy as np
import pandas as pd

from package.mcmc import ObservationData, PCPrior, SpatialGEV, TriMesh
from package.mcmc import XiConfig
from package.l_mq import CenteredGEV, LaplaceResult
from package.l_mq.sparse import SparseFactor
from .paths import ROOT, normalize_dataset, target_paths


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_target(dataset, root=ROOT):
    """Load one recorded statistical target without fitting or sampling.

    Parameters
    ----------
    dataset : str
        UK, France, or Canada; lowercase aliases work.
    root : str or pathlib.Path, optional
        Root of this copied project, discovered from this file by default.

    Returns
    -------
    model : package.mcmc.SpatialGEV
        Selected observations and mesh with the recorded model settings.
    audit, settings : dict
        Current input audit and sampler configuration.
    """
    dataset = normalize_dataset(dataset)
    paths = target_paths(root, dataset)
    case = paths['case'].name
    config_path = ROOT / 'package/_shared/configurations'
    settings = json.loads((config_path / f'{case}_mcmc.json').read_text())
    audit = json.loads((ROOT / 'data/input_manifest.json').read_text())[case]
    if 'selection' in audit:
        from .preprocessing import load_rules

        if audit['selection'] != load_rules():
            raise ValueError('Selection rules changed; rebuild the clean data')
    if dataset == 'uk':
        key, value = 'src_id', 'annual_max_rainfall_mm'
    elif dataset == 'france':
        key, value = 'station_id', 'annual_max_temperature_c'
    else:
        key, value = 'fixed_station_id', 'max_monthly_snowfall_cm'

    stations = pd.read_csv(paths['stations'], dtype={key: str})
    table = pd.read_csv(paths['source_csv'], dtype={key: str})
    expected_excluded = {row[key] for row in audit['excluded_station_years']}
    if set(table[key]) - set(stations[key]) != expected_excluded:
        raise ValueError('The frozen station exclusions changed')

    table = table.loc[table[key].isin(stations[key])]
    table = table.sort_values([key, 'year'])
    if table.duplicated([key, 'year']).any():
        raise ValueError('Duplicate annual station observations')

    for name, hash_key in [('mesh', 'mesh_sha256'),
                           ('stations', 'stations_sha256')]:
        if file_hash(paths[name]) != audit[hash_key]:
            raise ValueError('Frozen input checksum changed: ' + name)

    if file_hash(paths['source_csv']) != audit['source_csv_sha256']:
        raise ValueError('Frozen annual observations changed')

    ids = stations[key].tolist()
    lookup = {station_id: i for i, station_id in enumerate(ids)}
    index = table[key].map(lookup).to_numpy(dtype=np.int64)
    xy = stations[['easting_km', 'northing_km']].to_numpy(dtype=float)
    data = ObservationData(table[value].to_numpy(), index, xy, ids)
    count_column = 'n_years' if dataset == 'france' else 'n_observations'
    np.testing.assert_array_equal(data.counts, stations[count_column])

    config = settings['model']
    model = SpatialGEV(
        data, mesh=TriMesh.load(paths['mesh']),
        mu_prior=PCPrior(**config['mu_prior']),
        logsigma_prior=PCPrior(**config['logsigma_prior']),
        mu_intercept=config['mu_intercept'],
        logsigma_intercept=config['logsigma_intercept'],
        xi=XiConfig(**settings['xi']),
        coordinate_units=config['coordinate_units'],
        response_units=config['response_units'])
    if (model.n_vertices != audit['mesh_vertices']
            or model.n_stations != audit['stations']
            or len(data.values) != audit['observed_maxima']):
        raise ValueError('The frozen target dimensions changed')

    return model, audit, settings


def load_saved_fit(dataset, root=ROOT):
    """Reconstruct the recorded Gaussian precision without optimization.

    Returns
    -------
    fit : package.l_mq.LaplaceResult
        Saved conditional mode and hyperparameter Gaussian construction.
    covariance : (N, 2, 2) np.ndarray
        Original conditional covariance at the N station locations.
    arrays : dict
        Unmodified saved mode, sensitivity, and covariance arrays.
    """
    dataset = normalize_dataset(dataset)
    model, _, _ = load_target(dataset, root)
    case = target_paths(root, dataset)['case']
    saved_report = json.loads(
        (case / 'l_mq/baseline_report.json').read_text())
    if saved_report.get('model_fingerprint') != model.fingerprint:
        raise ValueError('Saved L-MQ fit has a different model fingerprint; '
                         'preserve it and refit the current target')

    with np.load(case / 'l_mq/baseline_mq.npz') as saved:
        arrays = {name: saved[name].copy() for name in saved.files}

    centered = CenteredGEV(model)
    theta, mode = arrays['theta_mean'], arrays['field_mean']
    Q = centered.precisions(theta)[0]
    H = centered.conditional_terms(mode, theta, Q)[2]
    factor = SparseFactor(H)
    report = dict(reconstructed_from_saved_mode=True,
                  hyperparameters_refitted=False,
                  model_fingerprint=model.fingerprint)
    fit = LaplaceResult(centered, mode, theta, factor,
        arrays['theta_covariance'], arrays['sensitivity'], report)
    return fit, arrays['conditional_covariance'], arrays
