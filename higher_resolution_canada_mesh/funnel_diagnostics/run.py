"""Rank station-level mu--log-sigma funnels in both fitted posteriors."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

OUTPUT = Path(__file__).resolve().parent
BASE = OUTPUT.parent
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS']:
    os.environ[name] = '2'
os.environ['MPLCONFIGDIR'] = str(BASE / 'posterior_comparison/.mplconfig')
os.environ['XDG_CACHE_HOME'] = str(OUTPUT / '.cache')
sys.path.insert(0, str(BASE / 'mcmc/source_snapshot/vendor'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from lrsol_asis_gev import TriMesh
from source_snapshot.funnel_metric import bin_spread

METHODS = ('MCMC', 'SpatialGEV')
GRID = (60, 42)


def write_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def status(phase, **values):
    write_json(OUTPUT / 'status.json', dict(
        phase=phase, pid=os.getpid(),
        updated_utc=datetime.now(timezone.utc).isoformat(), **values))


def station_draws(arrays, interpolation, stations):
    ids = interpolation.vertices[stations]
    weights = interpolation.weights[stations]
    return tuple(np.sum(values[..., ids] * weights, axis=-1)
                 for values in arrays)


def load_inputs():
    folders = [BASE / 'mcmc', BASE / 'Canada_SpatialGEV']
    summaries = [json.loads((folder / 'summary.json').read_text())
                 for folder in folders]
    assert all(summary['complete'] for summary in summaries)
    metadata = json.loads((folders[0] / 'posterior/metadata.json').read_text())
    assert metadata['model_fingerprint'] == summaries[1]['model_fingerprint']
    mesh = TriMesh.load(BASE / 'mesh.npz')
    info = pd.read_csv(BASE / 'stations.csv')
    xy = info[['easting_km', 'northing_km']].to_numpy()
    interpolation = mesh.interpolation(xy)
    assert np.max(abs(interpolation.matrix() @ mesh.vertices - xy)) < 1e-8
    arrays = []
    for folder in folders:
        with np.load(folder / 'posterior/mesh.npz') as saved:
            assert np.array_equal(saved['vertices'], mesh.vertices)
            assert np.array_equal(saved['triangles'], mesh.triangles)
        with np.load(folder / 'posterior/data.npz') as saved:
            assert np.array_equal(saved['station_ids'], info.fixed_station_id)
            assert np.allclose(saved['station_xy'], xy, rtol=0, atol=1e-9)
        arrays.append(tuple(np.load(folder / 'posterior' / f'mesh_{name}.npy',
                                    mmap_mode='r')
                            for name in ['mu', 'logsigma']))
    samples = summaries[0]['samples_per_chain']
    assert arrays[0][0].shape[:2] == (5, samples)
    assert arrays[1][0].shape[:2] == (1, 25000)
    return info, interpolation, arrays, metadata['model_fingerprint']


def diagnose(info, interpolation, arrays, chunk=24):
    records, bin_rows = [], []
    for first in range(0, len(info), chunk):
        stop = min(first + chunk, len(info))
        selected = np.arange(first, stop)
        draws = [station_draws(a, interpolation, selected) for a in arrays]
        flat = [tuple(a.reshape(-1, stop - first) for a in pair)
                for pair in draws]
        cuts = np.quantile(flat[0][1], [.25, .5, .75], axis=0).T
        stats = []
        with np.errstate(divide='ignore', invalid='ignore'):
            for mu, eta in flat:
                counts, spread = bin_spread(mu, eta, cuts)
                assert np.all(counts.sum(axis=0) == len(mu))
                stats.append((counts, spread, spread[3] / spread[0]))
            chains = np.stack([bin_spread(mu, eta, cuts)[1]
                               for mu, eta in zip(*draws[0])])
            chain_scores = chains[:, 3] / chains[:, 0]
        for local, station in enumerate(selected):
            row = dict(station=int(station),
                       funnel_mcmc=float(stats[0][2][local]),
                       funnel_spatialgev=float(stats[1][2][local]),
                       mcmc_min_bin_count=int(stats[0][0][:, local].min()),
                       spatialgev_min_bin_count=int(
                           stats[1][0][:, local].min()),
                       mu_sd_mcmc=float(flat[0][0][:, local].std(ddof=1)),
                       mu_sd_spatialgev=float(
                           flat[1][0][:, local].std(ddof=1)),
                       mcmc_chain_score_se=float(
                           chain_scores[:, local].std(ddof=1) / np.sqrt(5)))
            for group in range(3):
                row[f'eta_cut{group + 1}'] = cuts[local, group]
            for chain in range(5):
                row[f'funnel_chain{chain + 1}'] = chain_scores[chain, local]
            records.append(row)
            for method, (counts, spread, _) in zip(METHODS, stats):
                for group in range(4):
                    entry = dict(station=int(station), method=method,
                                 bin=group + 1,
                                 count=int(counts[group, local]),
                                 conditional_mu_sd=spread[group, local])
                    bin_rows.append(entry)
        if first % (chunk * 10) == 0 or stop == len(info):
            status('scoring_stations', completed=stop, total=len(info))
            print(f'Scored {stop}/{len(info)} stations.', flush=True)
    table = pd.DataFrame(records).merge(info.reset_index(names='station'),
                                         on='station', validate='one_to_one')
    table['mcmc_valid'] = (np.isfinite(table.funnel_mcmc)
                           & (table.funnel_mcmc > 0))
    table['spatialgev_valid'] = (np.isfinite(table.funnel_spatialgev)
                                 & (table.spatialgev_min_bin_count >= 2)
                                 & (table.funnel_spatialgev > 0))
    table['mu_sd_ratio_spatialgev_mcmc'] = (
        table.mu_sd_spatialgev / table.mu_sd_mcmc)
    assert table.mcmc_valid.all()
    ranking = table.sort_values(['funnel_mcmc', 'station'],
                                 ascending=[False, True])
    ranking = ranking.reset_index(drop=True)
    ranking.insert(0, 'rank', np.arange(1, len(ranking) + 1))
    ranking.to_csv(OUTPUT / 'station_funnel_ranking.csv', index=False)
    spatial = table.sort_values(['funnel_spatialgev', 'station'],
                                  ascending=[False, True])
    spatial.to_csv(OUTPUT / 'spatialgev_funnel_ranking.csv', index=False)
    bins = pd.DataFrame(bin_rows)
    bins.to_csv(OUTPUT / 'conditional_mu_spread.csv', index=False)
    ranking.head(5).to_csv(OUTPUT / 'top5_mcmc.csv', index=False)
    return ranking.head(5), bins


def prepare_plots(top, interpolation, arrays):
    selected = top.station.to_numpy(dtype=int)
    draws = [station_draws(a, interpolation, selected) for a in arrays]
    np.savez_compressed(OUTPUT / 'top5_draws.npz', station=selected,
                         mcmc_mu=draws[0][0], mcmc_logsigma=draws[0][1],
                         spatialgev_mu=draws[1][0],
                         spatialgev_logsigma=draws[1][1])
    selections, checks, positive = [], [], []
    for local, (_, record) in enumerate(top.iterrows()):
        pairs = [tuple(values[..., local].ravel() for values in pair)
                 for pair in draws]
        extent = []
        for coordinate in range(2):
            values = np.concatenate([pair[coordinate] for pair in pairs])
            low, high = values.min(), values.max()
            pad = .025 * (high - low)
            extent.extend([low - pad, high + pad])
        binned = []
        cuts = record[['eta_cut1', 'eta_cut2', 'eta_cut3']].to_numpy(float)
        scores = [record.funnel_mcmc, record.funnel_spatialgev]
        for method, (mu, eta), score in zip(METHODS, pairs, scores):
            direct = (mu[eta > cuts[2]].std(ddof=1)
                      / mu[eta <= cuts[0]].std(ddof=1))
            assert np.isclose(direct, score, rtol=1e-9, atol=1e-9)
            figure, axis = plt.subplots()
            image = axis.hexbin(mu, eta, gridsize=GRID, extent=extent,
                                 mincnt=0)
            centers = image.get_offsets().copy()
            counts = np.asarray(image.get_array()).copy()
            plt.close(figure)
            assert counts.sum() == len(mu)
            percentages = 100 * counts / len(mu)
            positive.extend(percentages[percentages > 0])
            binned.append((centers, counts, percentages))
        assert np.array_equal(binned[0][0], binned[1][0])
        slug = re.sub('[^a-z0-9]+', '_', record.station_name.lower())
        slug = slug.strip('_')
        stem = f'{int(record["rank"]):02d}_{slug}'
        pd.DataFrame(dict(mu_center=binned[0][0][:, 0],
                           logsigma_center=binned[0][0][:, 1],
                           mcmc_count=binned[0][1].astype(int),
                           spatialgev_count=binned[1][1].astype(int),
                           mcmc_percent=binned[0][2],
                           spatialgev_percent=binned[1][2])).to_csv(
                               OUTPUT / 'hexagon_counts' / f'{stem}.csv',
                               index=False)
        selections.append(dict(record=record, pairs=pairs, extent=extent,
                                cuts=cuts, binned=binned, stem=stem))
        checks.append(dict(station=int(record.station),
                           direct_funnel_score_verified=True,
                           matching_hexagon_grid=True,
                           mcmc_draws=int(binned[0][1].sum()),
                           spatialgev_draws=int(binned[1][1].sum())))
    return selections, checks, LogNorm(min(positive), max(positive))


def add_panels(figure, axes, selection, norm):
    record = selection['record']
    scores = [record.funnel_mcmc, record.funnel_spatialgev]
    for axis, method, pair, binned, score in zip(
            axes, METHODS, selection['pairs'], selection['binned'], scores):
        image = axis.hexbin(*pair, gridsize=GRID, extent=selection['extent'],
                            mincnt=0, linewidths=0, cmap='viridis', norm=norm)
        image.set_array(np.ma.masked_where(binned[1] == 0, binned[2]))
        for cut in selection['cuts']:
            axis.axhline(cut, color='#b7c2ca', linewidth=.65, linestyle='--')
        axis.set(xlim=selection['extent'][:2], ylim=selection['extent'][2:],
                 xlabel='Location μ (cm)', ylabel='Log scale: log σ')
        axis.set_title(f'{int(record["rank"])}. {record.station_name} | '
                        f'{method}\nF = {score:.3f}; '
                        f'n = {int(record.n_observations)}', fontsize=10)
    return image


def make_plots(selections, bins, norm, mcmc_draws, laplace_draws):
    for selection in selections:
        figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.7),
                                     layout='constrained', sharex=True,
                                     sharey=True)
        image = add_panels(figure, axes, selection, norm)
        figure.colorbar(image, ax=axes, label='Draws per hexagon (%)',
                        fraction=.035, pad=.025)
        figure.savefig(OUTPUT / f'{selection["stem"]}.png', dpi=240)
        plt.close(figure)
    figure, axes = plt.subplots(5, 2, figsize=(11.8, 17.5),
                                 layout='constrained')
    for row, selection in enumerate(selections):
        axes[row, 1].sharex(axes[row, 0])
        axes[row, 1].sharey(axes[row, 0])
        image = add_panels(figure, axes[row], selection, norm)
    figure.suptitle('Canada: five strongest MCMC μ–log σ funnels\n'
                     f'MCMC: {mcmc_draws:,} draws | '
                     f'SpatialGEV: {laplace_draws:,} draws\n'
                     'Dashed lines: shared MCMC log σ quartile boundaries',
                     fontsize=14)
    figure.colorbar(image, ax=list(axes.flat),
                    label='Posterior draws per hexagon (%)',
                    fraction=.023, pad=.015, shrink=.5)
    figure.savefig(OUTPUT / 'top5_funnel_comparison.png', dpi=230)
    plt.close(figure)

    figure, axes = plt.subplots(1, 5, figsize=(18, 4.2),
                                 layout='constrained')
    for axis, selection in zip(axes, selections):
        record = selection['record']
        for method, color in zip(METHODS, ['#2166ac', '#d6604d']):
            subset = bins.loc[(bins.station == record.station)
                              & (bins.method == method)].sort_values('bin')
            axis.plot(subset.bin, subset.conditional_mu_sd, 'o-',
                      color=color, label=method, markersize=4)
        axis.set(title=f'{int(record["rank"])}. {record.station_name}',
                 xlabel='Shared log σ quartile bin',
                 ylabel='Conditional SD of μ (cm)', xticks=[1, 2, 3, 4],
                 ylim=(0, None))
        axis.title.set_fontsize(10)
    axes[0].legend()
    figure.suptitle('Location spread across log-scale quartiles', fontsize=16)
    figure.savefig(OUTPUT / 'top5_conditional_spread.png', dpi=230)
    plt.close(figure)


def main():
    lock = (OUTPUT / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.perf_counter()
    (OUTPUT / 'hexagon_counts').mkdir(exist_ok=True)
    status('loading_inputs')
    info, interpolation, arrays, fingerprint = load_inputs()
    top, bins = diagnose(info, interpolation, arrays)
    status('plotting_top_funnels')
    selections, checks, norm = prepare_plots(top, interpolation, arrays)
    chains, samples = arrays[0][0].shape[:2]
    laplace_draws = int(np.prod(arrays[1][0].shape[:2]))
    make_plots(selections, bins, norm, chains * samples, laplace_draws)
    source = OUTPUT / 'source_snapshot/funnel_metric.py'
    metadata = dict(
        complete=True, stations=len(info), model_fingerprint=fingerprint,
        definition='SD(mu | log_sigma > MCMC Q75) / '
        'SD(mu | log_sigma <= MCMC Q25)',
        selection='Five largest MCMC station-level funnel scores.',
        interpretation='Descriptive posterior geometry diagnostic; '
        'not a convergence test or a hypothesis-test p-value.',
        shared_bins='Pooled MCMC quartile boundaries reused for both methods.',
        mcmc_chains=chains, mcmc_samples_per_chain=samples,
        mcmc_total_draws=chains * samples,
        spatialgev_draws=laplace_draws, thinning=False,
        posterior_refitting=False,
        score_uncertainty='SE of five chain-specific scores using fixed '
        'pooled cuts; records between-chain variability.',
        plot_colors='Percentage of each method\'s draws per matched hexagon; '
        'logarithmic common color scale; empty cells white.',
        all_draws_plotted=True, matching_grid_within_each_station=True,
        top_funnel_checks=checks, elapsed_s=time.perf_counter() - started,
        source_sha256={str(path.relative_to(BASE)):
                       hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in [Path(__file__), source,
                                    BASE / 'mesh.npz', BASE / 'stations.csv']})
    write_json(OUTPUT / 'summary.json', metadata)
    print(top[['rank', 'station_name', 'n_observations', 'funnel_mcmc',
               'funnel_spatialgev']].to_string(index=False), flush=True)
    status('complete', stations=len(info), results='top5_mcmc.csv')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        status('failed', error=str(error), traceback=traceback.format_exc())
        raise
