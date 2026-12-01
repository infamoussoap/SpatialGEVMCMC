"""Compare saved LR-SOL and NUTS draws without running either sampler."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1]
                                       / 'results/.cache/matplotlib'))

import arviz as az
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr

plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from nuts_comparison.model import load_model
from package.mcmc.likelihood import return_level

OUTPUT = HERE / 'comparison'
METHODS = {'LR-SOL': 'mcmc', 'NUTS': 'rstan_full'}
STATS = ('mean', 'sd', 'q025', 'q975')
HYPER = ('rho_mu', 'tau_mu', 'rho_eta', 'tau_eta', 'xi')


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    def clean(item):
        if isinstance(item, dict):
            return {key: clean(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(value) for value in item]
        if isinstance(item, (float, np.floating)) and not np.isfinite(item):
            return None
        return item

    Path(path).write_text(json.dumps(clean(value), indent=2,
                                     allow_nan=False) + '\n')


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def log(message):
    print(message, flush=True)


def triangle_quadrature(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    u, v = np.meshgrid(nodes, nodes, indexing='ij')
    w = 2 * weights[:, None] * weights[None, :] * (1 - u)
    barycentric = np.stack((1 - u - (1 - u) * v,
                            u, (1 - u) * v), axis=-1)
    np.testing.assert_allclose(w.sum(), 1, atol=1e-14)
    return barycentric.reshape(-1, 3), w.ravel()


def area_average(mu, eta, xi, mesh, order=6):
    """Integrate the continuous P1-field return level over all triangles."""
    triangles = mesh.triangles
    points = mesh.vertices[triangles]
    a, b = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    area = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    area /= area.sum()
    barycentric, weights = triangle_quadrature(order)
    flat_mu = mu.reshape(-1, mu.shape[-1])
    flat_eta = eta.reshape(-1, eta.shape[-1])
    flat_xi = xi.ravel()
    output = np.empty(len(flat_mu))

    for first in range(0, len(output), 256):
        stop = min(first + 256, len(output))
        local_eta = flat_eta[first:stop, triangles]
        interpolated = np.einsum('btv,qv->btq', local_eta, barycentric)
        scale_average = (np.exp(interpolated) @ weights) @ area
        mu_average = flat_mu[first:stop, triangles].mean(axis=-1) @ area
        coefficient = return_level(0., 0., flat_xi[first:stop], 100)
        output[first:stop] = mu_average + coefficient * scale_average

    return output.reshape(xi.shape)


def load_groups(method, model):
    folder = HERE / METHODS[method] / 'posterior'
    hyper = np.load(folder / 'hyper_samples.npy')
    xi = np.load(folder / 'xi_samples.npy')
    mesh_mu = np.load(folder / 'mesh_mu.npy')
    mesh_eta = np.load(folder / 'mesh_logsigma.npy')
    station_mu = (model.B @ mesh_mu.reshape(-1, 100).T).T
    station_eta = (model.B @ mesh_eta.reshape(-1, 100).T).T
    shape = (*xi.shape, model.n_stations)
    station_mu = station_mu.reshape(shape)
    station_eta = station_eta.reshape(shape)
    station_z100 = return_level(station_mu, station_eta, xi[..., None], 100)
    mesh_z100 = return_level(mesh_mu, mesh_eta, xi[..., None], 100)

    network = np.stack((station_z100.mean(axis=-1),
                         station_z100.max(axis=-1)), axis=-1)
    spatial_mean = area_average(mesh_mu, mesh_eta, xi, model.mesh)
    # z100 is convex within each triangle: linear mu plus c(xi)*exp(eta),
    # with c(xi)>0. Its spatial maximum is therefore attained at a vertex.
    spatial = np.stack((spatial_mean, mesh_z100.max(axis=-1)), axis=-1)
    reference = area_average(mesh_mu[:, ::100], mesh_eta[:, ::100],
                             xi[:, ::100], model.mesh, order=10)
    error = float(abs(reference - spatial_mean[:, ::100]).max())
    if error > 1e-7:
        raise ValueError(f'Areal quadrature error is too large: {error}')

    groups = {
        'hyperparameters': np.concatenate((hyper, xi[..., None]), axis=-1),
        'station_mu': station_mu, 'station_eta': station_eta,
        'station_z100': station_z100, 'regional_network': network,
        'regional_spatial': spatial}
    if not all(np.isfinite(value).all() for value in groups.values()):
        raise ValueError('Nonfinite derived posterior draws')

    return groups, error


def group_names(group, count):
    if group == 'hyperparameters':
        return list(HYPER)
    if group == 'regional_network':
        return ['network_average_z100', 'network_maximum_z100']
    if group == 'regional_spatial':
        return ['area_average_z100', 'spatial_maximum_z100']

    return [f'{group}[{i}]' for i in range(count)]


def summarize_draws(values, method, group):
    """Estimate autocorrelation-aware errors for four posterior summaries."""
    rows = []
    names = group_names(group, values.shape[-1])
    for first in range(0, values.shape[-1], 24):
        block = np.asarray(values[..., first:first + 24])
        mean = block.mean(axis=(0, 1))
        sd = block.std(axis=(0, 1), ddof=1)
        quantiles = np.quantile(block, [.025, .975], axis=(0, 1))
        rhat = az.rhat(block, method='rank')
        bulk = az.ess(block, method='bulk')
        tail = az.ess(block, method='tail', prob=(.05, .95))
        mcse_mean = az.mcse(block, method='mean')

        # Delta method for the SD: estimate the long-run variance of its
        # squared-deviation influence function, not the ESS of the mean.
        squared = (block - mean)**2
        mcse_sd = az.mcse(squared, method='mean') / (2 * sd)
        mcse_lower = az.mcse(block, method='quantile', prob=.025)
        mcse_upper = az.mcse(block, method='quantile', prob=.975)
        mean_ess = az.ess(block, method='mean')
        sd_ess = az.ess(squared, method='mean')

        for i in range(block.shape[-1]):
            passed = bool(rhat[i] < 1.01 and min(bulk[i], tail[i]) >= 400)
            rows.append(dict(method=method, group=group,
                parameter=names[first + i], mean=mean[i], sd=sd[i],
                q025=quantiles[0, i], q975=quantiles[1, i],
                rhat=rhat[i], ess_bulk=bulk[i], ess_tail=tail[i],
                ess_mean=mean_ess[i], ess_squared_deviation=sd_ess[i],
                mcse_mean=mcse_mean[i], mcse_sd=mcse_sd[i],
                mcse_q025=mcse_lower[i], mcse_q975=mcse_upper[i],
                passed=passed))

    return pd.DataFrame(rows)


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues)
    valid = np.flatnonzero(np.isfinite(pvalues))
    order = valid[np.argsort(pvalues[valid])]
    ranked = pvalues[order]
    adjusted = np.maximum.accumulate(ranked * np.arange(len(ranked), 0, -1))
    result = np.full(len(pvalues), np.nan)
    result[order] = np.minimum(adjusted, 1)
    return result


def compare_summaries(summary):
    keys = ['group', 'parameter']
    lr = summary[summary.method == 'LR-SOL'].set_index(keys)
    nuts = summary[summary.method == 'NUTS'].set_index(keys).loc[lr.index]
    rows = []
    for key in lr.index:
        a, b = lr.loc[key], nuts.loc[key]
        for stat in STATS:
            errors = np.array([a['mcse_' + stat], b['mcse_' + stat]])
            assessable = bool(np.isfinite(errors).all() and (errors > 0).all())
            combined = np.hypot(*errors) if assessable else np.nan
            difference = a[stat] - b[stat]
            z = difference / combined
            rows.append(dict(group=key[0], parameter=key[1], statistic=stat,
                lr_sol=a[stat], nuts=b[stat], difference=difference,
                lr_sol_mcse=a['mcse_' + stat], nuts_mcse=b['mcse_' + stat],
                combined_mcse=combined, standardized_difference=z,
                agreement_assessable=assessable,
                within_1_96_mcse=(float(abs(z) <= 1.96)
                                  if assessable else np.nan),
                mcse_ratio_lr_over_nuts=(errors[0] / errors[1]
                                         if assessable else np.nan),
                difference_over_pooled_sd=difference / np.sqrt(
                    (a['sd']**2 + b['sd']**2) / 2),
                pvalue_normal_approx=2 * ndtr(-abs(z))))

    result = pd.DataFrame(rows)
    result['holm_pvalue_all'] = holm_adjust(result.pvalue_normal_approx)
    result['holm_significant_0_05'] = result.holm_pvalue_all < .05
    return result


def agreement_groups(comparison):
    rows = []
    grouped = comparison.groupby(['group', 'statistic'])
    for (group, statistic), frame in grouped:
        z = abs(frame.standardized_difference)
        ratio = frame.mcse_ratio_lr_over_nuts
        rows.append(dict(group=group, statistic=statistic, count=len(frame),
            estimable=int(frame.agreement_assessable.sum()),
            unavailable=int((~frame.agreement_assessable).sum()),
            median_abs_standardized_difference=float(z.median()),
            maximum_abs_standardized_difference=float(z.max()),
            fraction_within_1_96_mcse=float(frame.within_1_96_mcse.mean()),
            holm_significant=int(frame.holm_significant_0_05.sum()),
            median_mcse_ratio_lr_over_nuts=float(ratio.median()),
            maximum_mcse_ratio_lr_over_nuts=float(ratio.max()),
            fraction_lr_mcse_no_larger=float((ratio.dropna() <= 1).mean())))
    return pd.DataFrame(rows)


def load_timings():
    lr = read_json(HERE / 'mcmc/final_verification.json')
    nuts = read_json(HERE / 'rstan_full/summary.json')
    chains = nuts['chain_timing']
    # The maximum cumulative time across parallel workers is a measured
    # critical-path approximation; controller time additionally includes
    # starts, barriers, repeated diagnostics, and preflight validation.
    nuts_active = max(row['warmup_s'] + row['sampling_s'] for row in chains)
    return {
        'LR-SOL': dict(total_s=lr['whole_job_elapsed_s'],
            sampling_s=lr['sampler_timing']['sampling_wall_s'],
            active_s=lr['sampler_timing']['sampler_total_s'],
            warmup_s=lr['sampler_timing']['warmup_wall_s'],
            retained=lr['saved_draws_per_chain']),
        'NUTS': dict(total_s=nuts['controller_wall_s'],
            sampling_s=max(row['sampling_s'] for row in chains),
            active_s=nuts_active,
            warmup_s=max(row['warmup_s'] for row in chains),
            retained=nuts['retained_per_chain'])}


def efficiency_groups(summary, timings):
    rows = []
    for (method, group), frame in summary.groupby(['method', 'group']):
        timing = timings[method]
        row = dict(method=method, group=group, parameters=len(frame),
            runtime_s=timing['total_s'], sampling_s=timing['sampling_s'],
            max_rhat=frame.rhat.max(), min_bulk_ess=frame.ess_bulk.min(),
            min_tail_ess=frame.ess_tail.min(),
            failed=int((~frame.passed).sum()))
        for kind in ('bulk', 'tail'):
            values = frame['ess_' + kind]
            row['median_' + kind + '_ess_per_total_s'] = (
                values.median() / timing['total_s'])
            row['median_' + kind + '_ess_per_sampling_s'] = (
                values.median() / timing['sampling_s'])
        rows.append(row)

    result = pd.DataFrame(rows)
    for group in result.group.unique():
        reference = result[(result.method == 'NUTS') & (result.group == group)]
        for kind in ('bulk', 'tail'):
            column = 'median_' + kind + '_ess_per_total_s'
            mask = result.group == group
            result.loc[mask, 'relative_' + kind + '_efficiency'] = (
                result.loc[mask, column] / reference.iloc[0][column])
    return result


def coordinate_diagnostics(method):
    folder = HERE / METHODS[method] / 'posterior'
    values = np.load(folder / 'theta.npy', mmap_mode='r')
    rows = []
    for first in range(0, 205, 24):
        block = np.asarray(values[..., first:first + 24])
        if (not np.isfinite(block).all()
                or np.any(np.ptp(block, axis=1) == 0)):
            raise ValueError('Nonfinite states or a stuck sampler coordinate')
        rhat = az.rhat(block, method='rank')
        bulk = az.ess(block, method='bulk')
        tail = az.ess(block, method='tail', prob=(.05, .95))
        for i in range(block.shape[-1]):
            rows.append(dict(method=method, group='sampler_coordinates',
                parameter=f'theta[{first + i}]', rhat=rhat[i],
                ess_bulk=bulk[i], ess_tail=tail[i]))
    return pd.DataFrame(rows)


def batch_crosscheck(values, method):
    """Check the hyperparameter MCSEs with nonoverlapping batch means."""
    rows = []
    mean = values.mean(axis=(0, 1))
    sd = values.std(axis=(0, 1), ddof=1)
    quantiles = np.quantile(values, [.025, .975], axis=(0, 1))
    for batches in (20, 40, 80):
        length = values.shape[1] // batches
        part = values[:, :batches * length]
        transformed = {'mean': part,
                       'sd': (part - mean)**2 / (2 * sd)}
        for i, stat in enumerate(('q025', 'q975')):
            p = (.025, .975)[i]
            nearby = np.quantile(values, [p - .005, p + .005], axis=(0, 1))
            density = .01 / (nearby[1] - nearby[0])
            transformed[stat] = (part <= quantiles[i]) / density

        for stat, array in transformed.items():
            blocks = array.reshape(4, batches, length, 5).mean(axis=2)
            batch_means = blocks.reshape(-1, 5)
            se = batch_means.std(axis=0, ddof=1) / np.sqrt(4 * batches)
            for i, name in enumerate(HYPER):
                rows.append(dict(method=method, parameter=name,
                    statistic=stat, batches_per_chain=batches,
                    draws_per_batch=length, mcse_batch=se[i]))
    return pd.DataFrame(rows)


def main_table(summary, coordinates, timings):
    rows = []
    for method in METHODS:
        original = coordinates[coordinates.method == method]
        derived = summary[summary.method == method]
        full = pd.concat((original, derived), ignore_index=True)
        timing = timings[method]
        rows.append(dict(method=method, retained_per_chain=timing['retained'],
            runtime_s=timing['total_s'], active_sampler_s=timing['active_s'],
            max_rhat=full.rhat.max(), min_bulk_ess=full.ess_bulk.min(),
            min_tail_ess=full.ess_tail.min(),
            median_bulk_ess_per_s=(
                original.ess_bulk.median() / timing['total_s']),
            median_tail_ess_per_s=(
                original.ess_tail.median() / timing['total_s']),
            divergences=(0 if method == 'LR-SOL' else read_json(
                HERE / 'rstan_full/summary.json')['convergence']['nuts'][
                    'divergences']),
            divergence_diagnostic_applicable=method == 'NUTS',
            all_rhat_ess_pass=bool(full.rhat.max() < 1.01
                and min(full.ess_bulk.min(), full.ess_tail.min()) >= 400)))
    table = pd.DataFrame(rows)
    base = table[table.method == 'NUTS'].iloc[0]
    table['relative_bulk_efficiency'] = (
        table.median_bulk_ess_per_s / base.median_bulk_ess_per_s)
    table['relative_tail_efficiency'] = (
        table.median_tail_ess_per_s / base.median_tail_ess_per_s)
    return table


def plot_agreement(summary):
    nuts = read_json(HERE / 'rstan_full/summary.json')
    config = read_json(HERE / 'rstan_full/configuration.json')
    method = ('MAP/identity-initialized' if
              config['preconditioning']['method'] == 'map_identity'
              else 'MAP-preconditioned')
    count = nuts['convergence']['nuts']['divergences']
    rate = count / nuts['total_retained_draws']
    colors = {'station_mu': '#1f6b96', 'station_eta': '#39906a',
              'station_z100': '#b06a2f'}
    labels = {'station_mu': r'$\mu$ (mm)', 'station_eta': r'$\eta=\log\sigma$',
              'station_z100': r'$z_{100}$ (mm)'}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6))
    fig.subplots_adjust(top=.89, bottom=.14, left=.08, right=.98,
                        hspace=.35, wspace=.30)
    for col, group in enumerate(colors):
        a = summary[(summary.method == 'LR-SOL') & (summary.group == group)]
        b = summary[(summary.method == 'NUTS') & (summary.group == group)]
        for row, stat in enumerate(('mean', 'sd')):
            ax = axes[row, col]
            x, y = b[stat].to_numpy(), a[stat].to_numpy()
            xerr, yerr = b['mcse_' + stat], a['mcse_' + stat]
            ax.errorbar(x, y, xerr=1.96 * xerr, yerr=1.96 * yerr,
                        fmt='none', ecolor=colors[group], alpha=.18, lw=.5)
            ax.scatter(x, y, s=12, color=colors[group], alpha=.7,
                       edgecolors='none', rasterized=True)
            low = min((x - 1.96 * xerr).min(), (y - 1.96 * yerr).min())
            high = max((x + 1.96 * xerr).max(), (y + 1.96 * yerr).max())
            margin = .06 * (high - low)
            limits = (low - margin, high + margin)
            ax.plot(limits, limits, color='#555555', lw=1, linestyle='--')
            ax.set(xlim=limits, ylim=limits, aspect='equal',
                   xlabel='NUTS posterior ' + stat)
            if col == 0:
                ax.set_ylabel('LR-S-HMC posterior ' + stat)
            if row == 0:
                ax.set_title(labels[group])
            ax.grid(alpha=.15)
    fig.suptitle('Edinburgh: 100 vertices, 205 parameters, 277 stations',
                 fontsize=13, y=.98)
    fig.text(.5, .035, r'Dashed: identity. Bars: $\pm1.96$ Monte Carlo SE. '
             f'{method} NUTS: {count:,} divergences '
             + rf'({100 * rate:.3f}\%).',
             ha='center', fontsize=9, color='#555555')
    fig.savefig(OUTPUT / 'posterior_agreement.png', dpi=220)
    fig.savefig(OUTPUT / 'posterior_agreement.pdf')
    plt.close(fig)


def main():
    started = time.perf_counter()
    OUTPUT.mkdir(exist_ok=True)
    target = read_json(OUTPUT / 'target_validation.json')
    if not target['passed']:
        raise ValueError('Validate the common Stan/JAX target first')
    model = load_model()
    assert model.dim == 205 and model.n_vertices == 100
    timings = load_timings()
    frames, coordinates, crosschecks, quadrature = [], [], [], {}
    source_hashes = {}

    for method in METHODS:
        log(f'{method}: deriving station and regional quantities')
        groups, quadrature[method] = load_groups(method, model)
        for group, values in groups.items():
            log(f'{method}: {group}, shape {values.shape}')
            cache = OUTPUT / f'summary_{METHODS[method]}_{group}.csv'
            key_path = cache.with_suffix('.json')
            cache_key = dict(draw_sha256=hashlib.sha256(
                values.tobytes()).hexdigest(), arviz=az.__version__,
                summary_function=hashlib.sha256(inspect.getsource(
                    summarize_draws).encode()).hexdigest())
            if (cache.exists() and key_path.exists()
                    and read_json(key_path) == cache_key):
                frame = pd.read_csv(cache)
            else:
                frame = summarize_draws(values, method, group)
                frame.to_csv(cache, index=False)
                write_json(key_path, cache_key)
            frames.append(frame)

        coordinates.append(coordinate_diagnostics(method))
        crosschecks.append(batch_crosscheck(groups['hyperparameters'],
                                             method))

        for name in ('theta', 'hyper_samples', 'xi_samples', 'mesh_mu',
                     'mesh_logsigma'):
            path = HERE / METHODS[method] / 'posterior' / (name + '.npy')
            source_hashes[str(path.relative_to(HERE))] = file_hash(path)

    summary = pd.concat(frames, ignore_index=True)
    # Repeated draws can collapse an order-statistic MCSE interval. Such
    # zero estimates do not demonstrate exact knowledge of a tail quantile.
    for column in ('mcse_q025', 'mcse_q975'):
        invalid = ~np.isfinite(summary[column]) | (summary[column] <= 0)
        summary.loc[invalid, column] = np.nan
    coordinates = pd.concat(coordinates, ignore_index=True)
    coordinates.to_csv(OUTPUT / 'sampler_coordinate_diagnostics.csv',
                        index=False)
    pd.concat(crosschecks).to_csv(OUTPUT / 'mcse_crosscheck.csv', index=False)
    comparison = compare_summaries(summary)
    agreement = agreement_groups(comparison)
    efficiency = efficiency_groups(summary, timings)
    table = main_table(summary, coordinates, timings)
    for name, frame in [('posterior_summary', summary),
                         ('posterior_differences', comparison),
                         ('agreement_by_group', agreement),
                         ('efficiency_by_group', efficiency),
                         ('comparison_table', table)]:
        frame.to_csv(OUTPUT / (name + '.csv'), index=False)
    plot_agreement(summary)

    result = dict(model_fingerprint=model.fingerprint,
        vertices=100, parameters=205, stations=277, chains=4,
        timings=timings, thresholds=dict(rhat_strictly_below=1.01,
            ess_bulk_min=400, ess_tail_min=400),
        table=table.to_dict(orient='records'),
        agreement=agreement.to_dict(orient='records'),
        quadrature_6_vs_10_maximum_error_mm=quadrature,
        source_sha256=source_hashes,
        analysis_source_sha256=file_hash(__file__),
        analysis_seconds=time.perf_counter() - started)
    write_json(OUTPUT / 'summary.json', result)
    log(table.to_string(index=False))
    log(agreement.to_string(index=False))
    log(f'Finished analysis in {result["analysis_seconds"]:.1f} seconds.')


if __name__ == '__main__':
    main()
