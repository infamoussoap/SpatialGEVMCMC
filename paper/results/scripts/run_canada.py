"""Save segmented MCMC results and expose the configured Canada runner."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / 'results/Canada/mcmc'
MESH_FOLDER = ROOT / 'mesh/Canada'
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from package._shared.segment_assessment import (
    diagnostic_summary, field_diagnostics, file_hash, plot_traces, write_json)
from package.mcmc import (MCMCResult, ObservationData, PCPrior, SpatialGEV,
                           TriMesh, XiConfig)
from package.mcmc.result import ARRAY_NAMES

KEY_NAMES = ('rho_mu', 'tau_mu', 'rho_logsigma', 'tau_logsigma', 'xi')


def update_status(phase, **values):
    path = CASE / 'status.json'
    status = json.loads(path.read_text()) if path.exists() else {}
    if phase != 'complete':
        status['complete'] = False
        status.pop('stopping_reason', None)
    status.update(phase=phase, pid=os.getpid(),
                  updated_utc=datetime.now(timezone.utc).isoformat(), **values)
    write_json(path, status)
    print(f'{phase}: {json.dumps(values)}', flush=True)


def load_model(settings):
    started = time.perf_counter()
    source_csv = ROOT / settings['source_csv']
    stations = pd.read_csv(MESH_FOLDER / 'stations.csv', dtype=str)
    key = 'fixed_station_id'
    table = pd.read_csv(source_csv, dtype={key: str})
    ids = stations[key].tolist()
    excluded = set(table[key]) - set(ids)
    manifest = json.loads((ROOT / 'data/input_manifest.json').read_text())
    expected = manifest['Canada']['excluded_station_years']
    assert excluded == {row[key] for row in expected}
    removed = table.loc[~table[key].isin(ids), [key, 'year']]
    table = table.loc[table[key].isin(ids)].sort_values([key, 'year'])
    assert not table.duplicated([key, 'year']).any()
    lookup = {sid: i for i, sid in enumerate(ids)}
    indices = table[key].map(lookup).to_numpy(dtype=np.int64)
    xy = stations[['easting_km', 'northing_km']].to_numpy(dtype=float)
    values = table['max_monthly_snowfall_cm'].to_numpy()
    with np.load(MESH_FOLDER / 'data.npz', allow_pickle=False) as saved:
        assert np.array_equal(values, saved['values'])
        assert np.array_equal(indices, saved['station_index'])
        assert np.allclose(xy, saved['station_xy'], rtol=0, atol=1e-10)
    data = ObservationData(values, indices, xy, ids)
    assert np.array_equal(data.counts, stations['n_observations'].astype(int))
    config = settings['model']
    model = SpatialGEV(data, mesh=TriMesh.load(MESH_FOLDER / 'mesh.npz'),
                       mu_prior=PCPrior(**config['mu_prior']),
                       logsigma_prior=PCPrior(**config['logsigma_prior']),
                       mu_intercept=config['mu_intercept'],
                       logsigma_intercept=config['logsigma_intercept'],
                       xi=XiConfig(**settings['xi']),
                       coordinate_units=config['coordinate_units'],
                       response_units=config['response_units'])
    audit = dict(mesh_vertices=model.n_vertices, model_dimension=model.dim,
                 source_csv=str(source_csv),
                 source_csv_sha256=file_hash(source_csv),
                 mesh_sha256=file_hash(MESH_FOLDER / 'mesh.npz'),
                 stations_sha256=file_hash(MESH_FOLDER / 'stations.csv'),
                 excluded_station_years=removed.to_dict('records'),
                 model_fingerprint=model.fingerprint,
                 input_and_model_setup_s=time.perf_counter() - started,
                 model_setup_s=model.setup_s, **data.audit())
    write_json(CASE / 'input_audit.json', audit)
    return model


def append_draws(segment, model, buffers, start, maximum):
    folder = CASE / 'posterior'
    folder.mkdir(exist_ok=True)
    names = (*ARRAY_NAMES, *segment.metadata.get('extra_array_names', ()))
    for name in names:
        values = getattr(segment, name)
        if name not in buffers:
            shape = (segment.chains, maximum, *values.shape[2:])
            buffers[name] = np.lib.format.open_memmap(
                folder / f'{name}.npy', mode='w+', dtype=values.dtype,
                shape=shape)
        buffers[name][:, start:start + segment.samples] = values
        buffers[name].flush()
    for name in ['mesh_mu', 'mesh_logsigma']:
        if name not in buffers:
            buffers[name] = np.lib.format.open_memmap(
                folder / f'{name}.npy', mode='w+', dtype=np.float64,
                shape=(segment.chains, maximum, model.n_vertices))

    # Transform each contiguous segment without copying the cumulative chain.
    for first, stop, mu, eta, _ in segment.iter_predictors(
            model, on_mesh=True, batch_size=64):
        chain, draw = divmod(first, segment.samples)
        offset = 0
        while offset < stop - first:
            length = min(stop - first - offset, segment.samples - draw)
            target = np.s_[chain, start + draw:start + draw + length]
            buffers['mesh_mu'][target] = mu[offset:offset + length]
            buffers['mesh_logsigma'][target] = eta[offset:offset + length]
            offset += length
            chain, draw = chain + 1, 0
    for name in ['mesh_mu', 'mesh_logsigma']:
        buffers[name].flush()


def cumulative_result(buffers, first, latest, samples, segments):
    names = (*ARRAY_NAMES, *first.metadata.get('extra_array_names', ()))
    arrays = {name: buffers[name][:, :samples] for name in names}
    metadata = deepcopy(first.metadata)
    metadata.update(segment_saved_draws=samples,
                    total_retained_iterations=samples,
                    requested_draws_this_segment=samples,
                    allocated_draw_capacity=buffers['theta'].shape[1],
                    continuation_segments=[str(r.output) for r in segments],
                    complete=True)
    for key in ['sampling_wall_s', 'sampler_total_s', 'sampler_setup_s',
                'warmup_wall_s', 'reference_adaptation_s',
                'mcmc_compilation_s', 'sampling_compilation_s']:
        metadata['timing'][key] = sum(r.metadata['timing'].get(key, 0.)
                                      for r in segments)

    metadata['timing']['model_and_sampler_total_s'] = (
        metadata['timing'].get('model_setup_s', 0.)
        + metadata['timing']['sampler_total_s'])
    unknown = any(r.metadata['timing'].get(
        'recovered_partial_timing_unknown', False) for r in segments)
    metadata['timing']['recovered_partial_timing_unknown'] = unknown
    metadata['timing']['recorded_times_are_lower_bounds'] = unknown
    result = MCMCResult(arrays, metadata, latest.final_theta,
                        CASE / 'posterior')
    write_json(CASE / 'posterior' / 'metadata.json', metadata)
    write_json(CASE / 'posterior' / 'draw_manifest.json', dict(
        chains=result.chains, valid_draws_per_chain=samples,
        allocated_draw_capacity=buffers['theta'].shape[1],
        array_names=list(names), field_names=['mesh_mu', 'mesh_logsigma'],
        loading_note='Slice every saved array as array[:, :valid_draws].',
        checkpoint=str(latest.output / 'checkpoint.npz'),
        segments=[str(r.output) for r in segments]))
    return result


def check_protocol(result, first):
    meta = result.metadata
    assert result.chains == 5
    assert meta['production_start_iteration'] == 5000
    assert first.metadata['warmup_iterations_this_segment'] == 5000
    assert meta['freeze_iteration'] == 4500
    updates = [1000, 2000, 3000, 4000]
    assert [r['iteration'] for r in meta['adaptation_history']] == updates
    phases = first.metadata['timing']['warmup_phases']
    expected = [(f'reference window {i}/4', 1000) for i in range(1, 5)]
    expected += [('final angle tuning', 500), ('fixed settling', 500)]
    assert [(p['phase'], p['iterations']) for p in phases] == expected
    assert all(r['success'] and r['centered_geometry_preserved']
               and not r['chain_states_changed']
               for r in meta['adaptation_history'])
    for block in ['field', 'centered']:
        assert meta['kernel'][block]['steps'] == 8
        assert np.isclose(meta['kernel'][block]['max_total_angle'], np.pi / 2)
    angles = np.asarray(meta['frozen_angles'])
    assert np.all((angles > 0) & (angles <= np.pi / 2 + 1e-12))
    assert np.array_equal(angles, np.broadcast_to(angles[0], angles.shape))
    write_json(CASE / 'protocol_checks.json', dict(
        passed=True, chains=5, vectorized=True, burnin_iterations=5000,
        samples_per_chain=result.samples, integration_steps=8,
        maximum_rotation_degrees=90, reference_updates=updates,
        angle_freeze_iteration=4500, fixed_settling_iterations=500,
        angle_adaptation_iterations=4500,
        frozen_angles_degrees=np.rad2deg(angles).tolist(),
        model_fingerprint=meta['model_fingerprint']))


def check_convergence(result, buffers):
    samples = result.samples
    folder = CASE / 'convergence' / str(samples)
    folder.mkdir(parents=True, exist_ok=True)
    update_status('checking_convergence', retained_per_chain=samples)
    report = result.diagnostics(save_to=folder / 'sampler')
    fields = []
    seconds = result.metadata['timing']['sampling_wall_s']
    for name, label in [('mesh_mu', 'mu'), ('mesh_logsigma', 'logsigma')]:
        values = buffers[name][:, :samples]
        table = field_diagnostics(values, label, seconds, chunk_size=32)
        table['finite_draws'] = np.isfinite(values).all(axis=(0, 1))
        table['passed'] &= table['finite_draws'] & np.isfinite(table.mcse_mean)
        fields.append(table)
    field_table = pd.concat(fields, ignore_index=True)
    field_table.to_csv(folder / 'field_diagnostics.csv', index=False)
    key = report.table.loc[report.table.parameter.isin(KEY_NAMES)].copy()
    key.to_csv(folder / 'key_parameter_diagnostics.csv', index=False)
    summary = dict(samples_per_chain=samples,
                   key_parameters=diagnostic_summary(key),
                   all_sampler_parameters=diagnostic_summary(report.table),
                   physical_fields=diagnostic_summary(field_table, 'passed'),
                   thresholds=dict(rhat_strictly_below=1.01,
                                   ess_bulk_min=400, ess_tail_min=400),
                   passed=bool(report.screen['pass']
                               and field_table.passed.all()),
                   interpretation='Diagnostic screens do not prove '
                   'convergence.')
    write_json(folder / 'summary.json', summary)
    for name in ['field_diagnostics.csv', 'key_parameter_diagnostics.csv']:
        (CASE / name).write_bytes((folder / name).read_bytes())
    return summary


def save_outputs(result, buffers, model, history):
    samples = result.samples
    plot_traces(CASE, model, result)
    rows = []
    for chain in range(result.chains):
        for block, name in enumerate(result.metadata['acceptance_blocks']):
            rows.append(dict(chain=chain + 1, block=name,
                             acceptance=float(result.accepted[
                                 chain, :, block].mean()),
                             invalid_fraction=float(result.invalid_proposal[
                                 chain, :, block].mean())))
    pd.DataFrame(rows).to_csv(CASE / 'acceptance.csv', index=False)
    means = [buffers[name][:, :samples].mean(axis=(0, 1))
             for name in ['mesh_mu', 'mesh_logsigma']]
    pd.DataFrame(dict(easting_km=model.mesh.vertices[:, 0],
                      northing_km=model.mesh.vertices[:, 1],
                      mu_mean=means[0], logsigma_mean=means[1])).to_csv(
                          CASE / 'posterior_fields.csv', index=False)
    write_json(CASE / 'convergence_history.json', history)


def finalize_posterior(buffers, first, latest, samples, segments):
    folder = CASE / 'posterior'
    for name, values in list(buffers.items()):
        if values.shape[1] == samples:
            continue
        path = folder / f'{name}.npy'
        temporary = folder / f'{name}.trim.npy'
        target = np.lib.format.open_memmap(
            temporary, mode='w+', dtype=values.dtype,
            shape=(values.shape[0], samples, *values.shape[2:]))
        for start in range(0, samples, 250):
            stop = min(start + 250, samples)
            target[:, start:stop] = values[:, start:stop]
        target.flush()
        del target
        temporary.replace(path)
        buffers[name] = np.load(path, mmap_mode='r+')
    result = cumulative_result(buffers, first, latest, samples, segments)
    for name in ['frozen_reference.npz', 'mesh.npz', 'data.npz',
                 'spde_basis.npz']:
        source, target = latest.output / name, folder / name
        if target.exists():
            if file_hash(source) != file_hash(target):
                raise ValueError('Existing final asset differs: ' + name)
        else:
            os.link(source, target)
    checkpoint_path = latest.output / 'checkpoint.npz'
    with np.load(checkpoint_path, allow_pickle=False) as saved:
        checkpoint = {name: saved[name].copy() for name in saved.files}
    checkpoint['metadata'] = np.asarray(json.dumps(result.metadata))
    np.savez_compressed(folder / 'checkpoint.npz', **checkpoint)
    return result


def main():
    from results.scripts.run_segmented_mcmc import run_case

    run_case('Canada')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        update_status('failed', error=str(error),
                      traceback=traceback.format_exc())
        raise
