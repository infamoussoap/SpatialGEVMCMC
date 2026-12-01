"""Attribute paired TMC return-level translations on mapped land."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FULL = ROOT / 'experiments/regional_full_partitions'
REGIONAL = ROOT / 'experiments/regional_area_experiments'
sys.path.insert(0, str(FULL))

import numba as nb
import numpy as np
import pandas as pd

from scalar_moments import (DrawAdapter, file_hash, integrate_saved,
                            prepare_cache, read_json, write_json)
from draw_adapter import coefficient

COUNTRIES = ['UK', 'France', 'Canada']
UNITS = dict(UK='mm', France='degrees Celsius', Canada='cm')


def location_weights(cache, vertices):
    weights = np.zeros((len(cache['maximum_basis_L1_change']), vertices))
    for vertex in range(3):
        index = (cache['region_index'], cache['vertex_ids'][:, vertex])
        np.add.at(weights, index, cache['location'][:, vertex])
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-10, rtol=0)
    return weights


def assess_country(country):
    print(country, 'preparing verified inputs', flush=True)
    adapter = DrawAdapter(country)
    adapter.ensure_gaussian_cache(progress=False)
    geometry = REGIONAL / 'cache' / country / 'integration_geometry.npz'
    regions_path = geometry.parent / 'regions.json'
    regions = read_json(regions_path)
    config_path = REGIONAL / 'outputs' / country / 'configuration.json'
    config = read_json(config_path)
    complete_path = config_path.with_name('complete.json')
    complete = read_json(complete_path)
    assert complete['complete']
    assert complete['next_draw']['MQ'] == 20000
    assert complete['next_draw']['TAYLOR_THIRD'] == 20000
    assert file_hash(geometry) == config['geometry_sha256']
    assert adapter.source_manifest()['signature'] == (
        config['adapter_source_signature'])

    if country == 'UK':
        moment_path = HERE / 'cache/UK/scalar_moments.npz'
        if not moment_path.with_suffix('.json').exists():
            prepare_cache(country, geometry, moment_path)
    else:
        moment_path = FULL / 'cache' / country / 'validation_moments.npz'
    metadata_path = moment_path.with_suffix('.json')
    metadata = read_json(metadata_path)
    assert metadata['geometry_sha256'] == file_hash(geometry)
    assert metadata['arrays_sha256'] == file_hash(moment_path)
    assert metadata['adapter_source_signature'] == (
        adapter.source_manifest()['signature'])
    cache = dict(np.load(moment_path))
    weights = location_weights(cache, adapter.n_vertices)
    location = weights @ adapter.field_shifts['TAYLOR_THIRD'][
        :adapter.n_vertices]

    paths = {method: REGIONAL / 'outputs' / country / method
             / 'area_average.npy' for method in ['MQ', 'TAYLOR_THIRD']}
    saved = {method: np.load(path, mmap_mode='r')
             for method, path in paths.items()}
    paired_change = saved['TAYLOR_THIRD'] - saved['MQ']
    assert paired_change.shape == (20000, len(regions))
    scale_change = np.zeros_like(paired_change)
    maximum_identity_error = 0.
    maximum_scale_error_bound = 0.
    maximum_saved_error = 0.
    for first, stop, fields, xi in adapter.iter_approximations(256):
        scale_values, bounds = {}, {}
        for method in ['MQ', 'TAYLOR_THIRD']:
            mu, eta = fields[method]
            values, bound = integrate_saved(np.zeros_like(mu), eta,
                                             coefficient(xi), cache)
            assert np.isfinite(values).all() and np.isfinite(bound).all()
            scale_values[method], bounds[method] = values, bound
            locations = mu @ weights.T
            difference = np.abs(values + locations - saved[method][first:stop])
            maximum_saved_error = max(maximum_saved_error,
                                       float(difference.max()))
            assert (difference <= bound + 1e-9
                    + 1e-11 * np.abs(saved[method][first:stop])).all()
        amount = scale_values['TAYLOR_THIRD'] - scale_values['MQ']
        scale_change[first:stop] = amount
        discrepancy = np.abs(paired_change[first:stop] - location - amount)
        maximum_identity_error = max(maximum_identity_error,
                                      float(discrepancy.max()))
        bound = bounds['MQ'] + bounds['TAYLOR_THIRD']
        maximum_scale_error_bound = max(maximum_scale_error_bound,
                                         float(bound.max()))
        assert (discrepancy <= bound + 2e-9
                + 1e-11 * np.abs(paired_change[first:stop])).all()

    rows = []
    for j, region in enumerate(regions):
        delta = paired_change[:, j]
        scale = scale_change[:, j]
        rows.append(dict(country=country, region_id=region['region_id'],
            region=region['region'], unit=UNITS[country], draws=len(delta),
            location_change=float(location[j]),
            scale_change_mean=float(scale.mean()),
            scale_change_mcse=float(scale.std(ddof=1) / np.sqrt(len(scale))),
            total_change_mean=float(delta.mean()),
            total_change_mcse=float(delta.std(ddof=1) / np.sqrt(len(delta))),
            identity_mean_error=float(abs(delta.mean() - location[j]
                                          - scale.mean())),
            paired_change_min=float(delta.min()),
            paired_change_max=float(delta.max())))
    input_paths = [geometry, regions_path, moment_path, metadata_path,
                   config_path, complete_path, *paths.values(),
                   adapter.case / 'l_mq_tmc/TAYLOR_THIRD.npz',
                   adapter.cache / 'validation.json']
    report = dict(country=country, model_fingerprint=adapter.model_fingerprint,
        adapter_source_signature=adapter.source_manifest()['signature'],
        same_gaussian_innovations_and_hyperparameters=True,
        draws=adapter.approximation_draws,
        maximum_per_draw_identity_error=maximum_identity_error,
        maximum_saved_B_reconstruction_error=maximum_saved_error,
        maximum_scale_compression_bound=maximum_scale_error_bound,
        integration='Positive parent-triangle moments of exp(P1 eta) with '
            'the original affine projection Jacobian. Location uses the '
            'original P1 basis before any roundoff simplex projection.',
        location_weight_sum=weights.sum(axis=1).tolist(),
        input_sha256={str(path.relative_to(ROOT)): file_hash(path)
                      for path in input_paths},
        validated_all_20000_paired_draws=True, new_sampling=False,
        source_arrays_modified=False)
    print(country, 'validated every paired draw', json.dumps(rows), flush=True)
    return rows, report


def make_table(frame):
    lines = [r'\begin{table}[htbp]', r'\centering\small',
        r'\caption{Area-weighted attribution of the paired '
        r'L-MQ-TMC minus L-MQ change for the headline regions. '
        r'The location shift is integrated exactly on the adopted '
        r'affine-Jacobian geometry; scale and total entries average the '
        r'20,000 paired approximate draws. Values are in response units '
        r'(UK: mm; France: degrees Celsius; Canada: cm). These are changes '
        r'between finite-moment approximations, not MCMC posterior means.}',
        r'\label{tab:attribution}', r'\begin{tabular}{llrrr}', r'\toprule',
        r'Dataset & Region & Location & Scale & Total\\', r'\midrule']
    for _, row in frame.iterrows():
        name = row['region'].replace("ô", r'\^o')
        values = [f"${row[key]:+.4f}$" for key in ['location_change',
            'scale_change_mean', 'total_change_mean']]
        lines += [' & '.join([row['country'], name, *values]) + r'\\']
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}',
                               r'\end{table}']) + '\n'


def main():
    nb.set_num_threads(min(10, nb.config.NUMBA_NUM_THREADS))
    rows, reports = [], []
    for country in COUNTRIES:
        current, report = assess_country(country)
        rows.extend(current)
        reports.append(report)
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / 'all_detailed_region_attribution.csv', index=False)
    headline = frame.groupby('country', sort=False).head(2)
    headline.to_csv(HERE / 'headline_region_attribution.csv', index=False)
    table = HERE / 'areal_decomposition.tex'
    table.write_text(make_table(headline))
    output_paths = [HERE / 'all_detailed_region_attribution.csv',
                    HERE / 'headline_region_attribution.csv', table]
    write_json(HERE / 'validation.json', dict(
        completed_utc=datetime.now(timezone.utc).isoformat(), passed=True,
        countries=reports, threads=10, no_new_MCMC=True,
        finite_approximation_attribution_only=True,
        interpretation='Empirical averages of exact paired-draw translation '
            'identities. MCSE uses the independent Gaussian reconstruction '
            'draw stream. No finite moment of the MCMC target is assumed.',
        outputs={str(path.relative_to(ROOT)): file_hash(path)
                 for path in output_paths}, source_sha256=file_hash(
                     Path(__file__))))


if __name__ == '__main__':
    main()
