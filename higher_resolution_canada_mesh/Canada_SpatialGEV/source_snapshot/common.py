"""Finalized inputs, retained-draw analysis, and local MCMC reporting."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

import numpy as np
import pandas as pd

from lrsol_asis_gev import (MCMCResult, ObservationData, PCPrior, SpatialGEV,
                      TriMesh, XiConfig)

from paths import dataset_name

BASE = ROOT
SAMPLERS = ('blocked_asis_median_fields',)
DATASETS = ('UK', 'Canada')


def settings_for(dataset):
    settings = json.loads((BASE / 'settings.json').read_text())
    settings['model'] = settings.pop('datasets')[dataset]
    settings['seed'] = settings.pop('seeds')[dataset]
    settings['dataset'] = dataset
    return settings


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()


def snapshot_sources(case):
    """Record hashes of the pinned implementation and local runner."""
    paths = [p for p in ROOT.rglob('*.py') if '__pycache__' not in p.parts]
    hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in paths}
    for name in ['run.py', 'launch.py']:
        hashes['../' + name] = file_hash(Path(case) / name)
    write_json(Path(case) / 'source_hashes.json', hashes)


def load_model(dataset, settings):
    """Match final CSV maxima to the finalized mesh's station ordering."""
    started = time.perf_counter()
    folder = ROOT.parent.parent
    stations = pd.read_csv(folder / 'stations.csv', dtype=str)
    if dataset == 'UK':
        key, value = 'src_id', 'annual_max_rainfall_mm'
        filename = 'midas_annual_max_daily_rainfall_1996_2025_clean.csv'
        expected_excluded = set()
    else:
        key, value = 'fixed_station_id', 'max_monthly_snowfall_cm'
        filename = ('eccc_annual_max_monthly_snowfall_1996_2025_clean_coord'
                    '_fixed_nonzero.csv')
        expected_excluded = {'8101002_01', '8204195_01'}
    source = ROOT.parents[2] / 'Experiments/finalized_data' / filename
    table = pd.read_csv(source, dtype={key: str})
    ids = stations[key].tolist()
    excluded = set(table[key]) - set(ids)
    if excluded != expected_excluded:
        raise ValueError(f'Unexpected excluded stations: {sorted(excluded)}')
    removed = table.loc[~table[key].isin(ids), [key, 'year']]
    table = table.loc[table[key].isin(ids)].sort_values([key, 'year'])
    if table.duplicated([key, 'year']).any():
        raise ValueError('Duplicate station-year maxima')
    lookup = {sid: i for i, sid in enumerate(ids)}
    indices = table[key].map(lookup).to_numpy(dtype=np.int64)
    xy = stations[['easting_km', 'northing_km']].to_numpy(dtype=float)
    data = ObservationData(table[value].to_numpy(), indices, xy, ids)
    expected = stations['n_observations'].to_numpy(dtype=int)
    if not np.array_equal(data.counts, expected):
        raise ValueError('CSV block counts differ from finalized stations')
    config = settings['model']
    model = SpatialGEV(
        data, mesh=TriMesh.load(folder / 'mesh.npz'),
        mu_prior=PCPrior(**config['mu_prior']),
        logsigma_prior=PCPrior(**config['logsigma_prior']),
        mu_intercept=config['mu_intercept'],
        logsigma_intercept=config['logsigma_intercept'],
        xi=XiConfig(**settings['xi']),
        coordinate_units=config['coordinate_units'],
        response_units=config['response_units'])
    audit = dict(dataset=dataset, mesh_vertices=model.n_vertices,
                 model_dimension=model.dim, station_set='finalized mesh',
                 excluded_station_years=removed.to_dict('records'),
                 source_csv=str(source), source_csv_sha256=file_hash(source),
                 mesh_sha256=file_hash(folder / 'mesh.npz'),
                 stations_sha256=file_hash(folder / 'stations.csv'),
                 model_fingerprint=model.fingerprint,
                 input_and_model_setup_s=time.perf_counter() - started,
                 model_setup_s=model.setup_s, **data.audit())
    previous = ROOT.parent.parent / 'mcmc/input_audit.json'
    if previous.exists():
        expected = json.loads(previous.read_text())
        for key in ['model_fingerprint', 'source_csv_sha256',
                    'mesh_sha256', 'stations_sha256']:
            if audit[key] != expected[key]:
                raise ValueError(f'MCMC input mismatch: {key}')
        audit['matches_high_resolution_mcmc'] = True
    elif '--check-inputs' not in sys.argv:
        raise FileNotFoundError('Run high-resolution MCMC first')
    return model, audit


def field_draws(case, model, result):
    """Persist both physical fields for all retained draws on mesh vertices."""
    folder = case / 'posterior'
    shape = (result.chains, result.samples, model.n_vertices)
    paths = [folder / 'mesh_mu.npy', folder / 'mesh_logsigma.npy']
    manifest = folder / 'derived_fields.json'
    digest = result.metadata['frozen_reference_digest']
    expected = dict(shape=list(shape), model_fingerprint=model.fingerprint,
                    reference_digest=digest)
    if manifest.exists() and json.loads(manifest.read_text()) == expected:
        arrays = [np.load(path, mmap_mode='r') for path in paths]
        if all(array.shape == shape for array in arrays):
            return arrays
    arrays = [np.lib.format.open_memmap(path, mode='w+', dtype=float,
                                        shape=shape) for path in paths]
    flat = [array.reshape(-1, model.n_vertices) for array in arrays]
    for first, stop, mu, eta, _ in result.iter_predictors(
            model, on_mesh=True, batch_size=128):
        flat[0][first:stop], flat[1][first:stop] = mu, eta
    for array in arrays:
        array.flush()
    write_json(manifest, expected)
    return arrays


def field_diagnostics(values, label, seconds, chunk_size=64):
    """Rank R-hat, bulk/tail ESS, and ESS per sampling wall second."""
    import arviz as az
    import xarray as xr

    rows = []
    for first in range(0, values.shape[-1], chunk_size):
        array = np.asarray(values[..., first:first + chunk_size])
        data = xr.Dataset({'value': (('chain', 'draw', 'coordinate'), array)})
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rhat = np.asarray(az.rhat(data, method='rank')['value'])
            bulk = np.asarray(az.ess(data, method='bulk')['value'])
            tail = np.asarray(az.ess(data, method='tail',
                                     prob=(.05, .95))['value'])
            mcse = np.asarray(az.mcse(data, method='mean')['value'])
        mean, sd = array.mean(axis=(0, 1)), array.std(axis=(0, 1), ddof=1)
        for i in range(array.shape[-1]):
            stuck = bool(np.any(np.ptp(array[..., i], axis=1) == 0))
            finite = bool(np.isfinite([rhat[i], bulk[i], tail[i]]).all())
            passed = bool(finite and not stuck and rhat[i] < 1.01
                          and min(bulk[i], tail[i]) >= 400)
            rows.append(dict(parameter=f'{label}[{first+i}]',
                             vertex=first + i, mean=mean[i], sd=sd[i],
                             rhat=rhat[i], ess_bulk=bulk[i], ess_tail=tail[i],
                             mcse_mean=mcse[i], stuck_chain=stuck,
                             ess_bulk_per_second=bulk[i] / seconds,
                             ess_tail_per_second=tail[i] / seconds,
                             passed=passed))
    return pd.DataFrame(rows)


def finite_stat(values, function):
    values = np.asarray(values, dtype=float)
    return float(function(values)) if np.isfinite(values).all() else None


def diagnostic_summary(table, passed='pass'):
    return dict(parameters=len(table), failed=int((~table[passed]).sum()),
                max_rhat=finite_stat(table['rhat'], np.max),
                min_bulk_ess=finite_stat(table['ess_bulk'], np.min),
                median_bulk_ess=finite_stat(table['ess_bulk'], np.median),
                min_tail_ess=finite_stat(table['ess_tail'], np.min),
                min_bulk_ess_per_second=finite_stat(
                    table['ess_bulk_per_second'], np.min),
                median_bulk_ess_per_second=finite_stat(
                    table['ess_bulk_per_second'], np.median))


def plot_mean_fields(case, model, means, limits=None, save_pdf=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.tri as tri

    dataset = dataset_name(case)
    geometry_path = ROOT / 'finalized_meshes' / dataset
    geometry_file = geometry_path / 'design_geometry.geojson'
    geometry = json.loads(geometry_file.read_text())
    rings = []
    for feature in geometry['features']:
        if feature['properties'].get('region') != 'land':
            continue
        geom = feature['geometry']
        polygons = ([geom['coordinates']] if geom['type'] == 'Polygon'
                    else geom['coordinates'])
        for polygon in polygons:
            rings.extend(np.asarray(ring) / 1000 for ring in polygon)
    xy = model.mesh.vertices
    mesh = tri.Triangulation(xy[:, 0], xy[:, 1], model.mesh.triangles)
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), layout='constrained')
    units = model.response_units
    labels = (f'Location μ ({units})', f'Log scale (σ measured in {units})')
    for i, (axis, values, label) in enumerate(zip(axes, means, labels)):
        low, high = (limits[i] if limits is not None
                     else (float(np.min(values)), float(np.max(values))))
        image = axis.tripcolor(mesh, values, shading='gouraud', cmap='viridis',
                               vmin=low, vmax=high, rasterized=True)
        for ring in rings:
            axis.plot(ring[:, 0], ring[:, 1], color='black', linewidth=.45)
        axis.set_aspect('equal')
        axis.set_xlabel('Easting (km)')
        axis.set_ylabel('Northing (km)')
        axis.set_title(label)
        fig.colorbar(image, ax=axis, fraction=.045, pad=.025)
    fig.suptitle(f'{dataset}: lrsol_asis_gev\nPosterior means, all draws')
    for extension in (('png', 'pdf') if save_pdf else ('png',)):
        fig.savefig(case / f'posterior_means.{extension}', dpi=180)
    plt.close(fig)


def plot_traces(case, model, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    values = list(result.hyperparameters.items()) + [('xi', result.xi_samples)]
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), layout='constrained')
    for axis, (name, array) in zip(axes.flat, values):
        for chain in range(result.chains):
            axis.plot(np.arange(1, result.samples + 1), array[chain],
                      linewidth=.45, alpha=.7, label=f'Chain {chain+1}')
        axis.set_title(name)
        axis.set_xlabel('Retained iteration')
    axes.flat[len(values)].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[len(values)].legend(handles, labels, loc='center', frameon=False)
    fig.suptitle(f'{case.name}: lrsol_asis_gev', y=1.015)
    fig.savefig(case / 'parameter_traces.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def analyze(case, model, result, audit, save_pdf=True):
    import arviz as az

    started = time.perf_counter()
    timing = result.metadata['timing']
    seconds = timing['sampling_wall_s']
    print('Computing all-coordinate diagnostics...', flush=True)
    with az.rc_context({'stats.ci_prob': .95}):
        report = result.diagnostics(model=model, save_to=case / 'diagnostics')
    names = ['rho_mu', 'tau_mu', 'rho_logsigma', 'tau_logsigma', 'xi']
    key = report.table.loc[report.table['parameter'].isin(names)].copy()
    key.to_csv(case / 'key_parameter_diagnostics.csv', index=False)
    print('Transforming all retained draws to physical fields...', flush=True)
    fields = field_draws(case, model, result)
    tables = [field_diagnostics(array, label, seconds) for array, label in
              zip(fields, ('mu', 'logsigma'))]
    field_table = pd.concat(tables, ignore_index=True)
    field_table.to_csv(case / 'field_diagnostics.csv', index=False)
    means = [table['mean'].to_numpy() for table in tables]
    nodal = pd.DataFrame(dict(easting_km=model.mesh.vertices[:, 0],
                             northing_km=model.mesh.vertices[:, 1],
                             mu_mean=means[0], logsigma_mean=means[1],
                             mu_sd=tables[0]['sd'].to_numpy(),
                             logsigma_sd=tables[1]['sd'].to_numpy()))
    nodal.to_csv(case / 'posterior_fields.csv', index=False)
    station_file = (ROOT / 'finalized_meshes' / dataset_name(case)
                    / 'stations.csv')
    stations = pd.read_csv(station_file)
    stations['mu_mean'] = model.interpolation.apply(means[0])
    stations['logsigma_mean'] = model.interpolation.apply(means[1])
    stations.to_csv(case / 'station_posterior_means.csv', index=False)
    plot_mean_fields(case, model, means, save_pdf=save_pdf)
    plot_traces(case, model, result)

    acceptance = []
    for chain in range(result.chains):
        for block, name in enumerate(result.metadata['acceptance_blocks']):
            acceptance.append(dict(
                chain=chain + 1, block=name,
                acceptance=float(result.accepted[chain, :, block].mean()),
                mean_accept_probability=float(
                    result.accept_probability[chain, :, block].mean()),
                invalid_fraction=float(
                    result.invalid_proposal[chain, :, block].mean()),
                warmup_acceptance=result.metadata[
                    'warmup_acceptance_by_chain'][chain][block],
                warmup_invalid_fraction=result.metadata[
                    'warmup_invalid_by_chain'][chain][block]))
    pd.DataFrame(acceptance).to_csv(case / 'acceptance.csv', index=False)
    input_setup_s = audit['input_and_model_setup_s'] + sum(
        item['input_and_model_setup_s'] for item in
        result.metadata.get('continuation_segments', []))
    times = dict(initialization_s=input_setup_s
                 + timing['sampler_setup_s'],
                 input_and_model_setup_s=input_setup_s,
                 sampler_initialization_s=timing['sampler_setup_s'],
                 laplace_reference_s=result.metadata['initialization_report'][
                     'elapsed_s'], burnin_s=timing['warmup_wall_s'],
                 sampling_s=seconds,
                 mcmc_compilation_s=timing['mcmc_compilation_s'],
                 sampling_compilation_s=timing['sampling_compilation_s'],
                 reference_adaptation_s=timing['reference_adaptation_s'],
                 other_run_overhead_s=timing['sampler_total_s']
                 - timing['sampler_setup_s'] - timing['warmup_wall_s']
                 - seconds,
                 analysis_s=time.perf_counter() - started)
    write_json(case / 'timing.json', times)
    pd.DataFrame([times]).to_csv(case / 'timing.csv', index=False)
    burnin = result.metadata['production_start_iteration']
    supplied = result.metadata['initialization_report'].get(
        'reference_type') in ('supplied', 'resumed')
    initialization_note = (
        'Initialization reuses the saved initial Laplace reference.'
        if supplied else
        'Initialization includes input/FEM setup and fresh Laplace fitting.')
    summary = dict(dataset=dataset_name(case),
                   sampler=result.metadata['sampler'],
                   implementation_package='lrsol_asis_gev',
                   chains=result.chains, burnin_iterations=burnin,
                   samples_per_chain=result.samples,
                   total_retained_draws=result.chains * result.samples,
                   timing=times, key_parameters=diagnostic_summary(key),
                   all_sampler_parameters=diagnostic_summary(report.table),
                   physical_fields=diagnostic_summary(field_table, 'passed'),
                   reference_update_iterations=[item['iteration'] for item in
                       result.metadata['adaptation_history']],
                   reference_fit_success=[item['success'] for item in
                       result.metadata['adaptation_history']],
                   frozen_angles=result.metadata['frozen_angles'],
                   angle_freeze_iteration=result.metadata['freeze_iteration'],
                   chain_seeds=result.metadata['chain_seeds'],
                   ess_definition='Rank-normalized bulk and tail ESS',
                   tail_ess_quantiles=[.05, .95],
                   ess_per_second_denominator='Five-chain sampling wall '
                   'time', sampling_time_includes_file_io=True,
                   burnin_samples_saved=False,
                   sampling_time_excludes_analysis=True,
                   independent_chain_random_streams=True,
                   burnin_adaptation='Shared reference and block angles',
                   diagnostic_thresholds=dict(rhat=1.01, ess_bulk=400,
                                              ess_tail=400),
                   model_fingerprint=model.fingerprint, complete=True)
    write_json(case / 'summary.json', summary)
    lines = [f'{case.name}: lrsol_asis_gev',
             f'{result.chains} chains; {burnin} burn-in; '
             f'{result.samples} retained',
             initialization_note,
             'Burn-in includes reference adaptation and MCMC compilation.',
             'ESS/sec = pooled-chain ESS / sampling wall seconds '
             '(including I/O).',
             'Analysis is excluded from sampling time; no burn-in draws '
             'saved.',
             '', pd.DataFrame([times]).to_string(index=False), '',
             key[['parameter', 'mean', 'sd', 'rhat', 'ess_bulk', 'ess_tail',
                  'ess_bulk_per_second']].to_string(index=False), '',
             f'Failed sampler-coordinate screens: '
             f'{summary["all_sampler_parameters"]["failed"]}',
             'Failed mesh-field screens: '
             f'{summary["physical_fields"]["failed"]}',
             'Screens use R-hat < 1.01 and bulk/tail ESS >= 400.',
             'These finite-run diagnostic screens do not establish '
             'convergence.']
    (case / 'analysis.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    return summary

