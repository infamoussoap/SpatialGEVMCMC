"""Check batch-MCSE sensitivity and extremes in the saved comparison."""
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from nuts_comparison.compare_posteriors import (
    METHODS, OUTPUT, group_names, holm_adjust, load_groups, write_json)
from nuts_comparison.model import load_model
from package.mcmc.likelihood import return_level


def batch_errors(values, method, group):
    """Estimate MCSEs with three nonoverlapping batch lengths."""
    rows = []
    mean = values.mean(axis=(0, 1))
    sd = values.std(axis=(0, 1), ddof=1)
    quantiles = np.quantile(values, [.025, .975], axis=(0, 1))
    names = group_names(group, values.shape[-1])
    chains, draws, parameters = values.shape

    for batches in (20, 40, 80):
        length = draws // batches
        part = values[:, :batches * length]
        transformed = {'mean': part,
                       'sd': (part - mean)**2 / (2 * sd)}

        for i, statistic in enumerate(('q025', 'q975')):
            probability = (.025, .975)[i]
            nearby = np.quantile(values, [probability - .005,
                                         probability + .005], axis=(0, 1))
            width = nearby[1] - nearby[0]
            width = np.where(width > 0, width, np.nan)
            transformed[statistic] = (part <= quantiles[i]) * width / .01

        for statistic, array in transformed.items():
            blocks = array.reshape(chains, batches, length, parameters)
            means = blocks.mean(axis=2).reshape(-1, parameters)
            error = means.std(axis=0, ddof=1) / np.sqrt(len(means))

            for i, name in enumerate(names):
                rows.append(dict(method=method, group=group, parameter=name,
                    statistic=statistic, batches_per_chain=batches,
                    draws_per_batch=length, mcse=error[i]))

    return pd.DataFrame(rows)


def compare_batches(errors, differences):
    keys = ['group', 'parameter', 'statistic']
    frames = []

    for batches, frame in errors.groupby('batches_per_chain'):
        wide = frame.pivot(index=keys, columns='method', values='mcse')
        result = differences.set_index(keys).copy()
        combined = np.hypot(wide['LR-SOL'], wide['NUTS'])
        result['combined_batch_mcse'] = combined.where(combined > 0)
        result['batch_standardized_difference'] = (
            result.difference / result.combined_batch_mcse)
        pvalue = 2 * ndtr(-abs(result.batch_standardized_difference))
        result['batch_holm_pvalue'] = holm_adjust(pvalue)
        result['batches_per_chain'] = int(batches)
        frames.append(result.reset_index())

    return pd.concat(frames, ignore_index=True)


def inspect_extreme(method, model, value_gradient):
    """Inspect each method's largest spatial return-level draw."""
    folder = HERE / METHODS[method] / 'posterior'
    mu = np.load(folder / 'mesh_mu.npy')
    eta = np.load(folder / 'mesh_logsigma.npy')
    xi = np.load(folder / 'xi_samples.npy')
    levels = return_level(mu, eta, xi[..., None], 100)
    maxima = levels.max(axis=-1)
    index = np.unravel_index(np.argmax(maxima), maxima.shape)
    vertex = int(np.argmax(levels[index]))
    q = np.load(folder / 'theta.npy', mmap_mode='r')[index]
    value, gradient = value_gradient(jnp.asarray(q))
    centered = (maxima - maxima.mean())**2
    record = dict(method=method, chain=int(index[0]) + 1,
        draw=int(index[1]) + 1, mesh_vertex=vertex,
        z100_mm=float(maxima[index]), mu_mm=float(mu[index][vertex]),
        eta=float(eta[index][vertex]), xi=float(xi[index]),
        fraction_centered_sum_squares=float(centered[index] / centered.sum()),
        log_density=float(value), supported=bool(np.isfinite(value)),
        vertex_observation_weight=float(model.B[:, vertex].sum()))
    probe = dict(name=method + '_largest_spatial_maximum', q=q.tolist(),
        supported=record['supported'], log_density=float(value),
        gradient=np.asarray(gradient).tolist())

    return record, probe


def write_review(review, sensitivity, differences):
    """Describe the current draws using their measured diagnostic results."""
    largest = differences.loc[
        differences.standardized_difference.abs().idxmax()]
    mask = (sensitivity.group.eq(largest.group)
            & sensitivity.parameter.eq(largest.parameter)
            & sensitivity.statistic.eq(largest.statistic))
    rows = sensitivity.loc[mask]
    hyper = differences[differences.group.eq('hyperparameters')]
    regional = differences[differences.group.str.startswith('regional_')]
    config = json.loads((HERE / 'rstan_full/configuration.json').read_text())
    summary = json.loads((HERE / 'rstan_full/summary.json').read_text())
    divergences = summary['convergence']['nuts']['divergences']
    rejections = int(differences.holm_significant_0_05.sum())
    choices = ', '.join(
        f"{row['batches_per_chain']} batches: "
        f"{row['global_holm_rejections']} global Holm rejections"
        for row in review['batch_mcse'])
    lower = rows.batch_standardized_difference.abs().min()
    upper = rows.batch_standardized_difference.abs().max()
    p_lower = rows.batch_holm_pvalue.min()
    p_upper = rows.batch_holm_pvalue.max()
    lr, nuts = review['extremes']

    section = f'''<!-- completion-review:start -->
<h2>Interpretation and sensitivity review</h2>
<p>These results use {config['warmup']:,} NUTS warmup iterations and
{summary['retained_per_chain']:,} retained iterations per chain. The
primary analysis contains {len(differences):,} summary comparisons, with
{rejections} globally Holm-adjusted rejections at level 0.05. NUTS has
{divergences:,} retained divergences. The R-hat/ESS diagnostic screen
passed: {summary['diagnostic_screen_passed']}. MCSE checks assess
finite-run consistency; non-rejection does not establish equivalence.</p>
<p>The largest absolute primary difference is
{largest.parameter}, {largest.statistic}: LR-S-HMC {largest.lr_sol:.5g}
and NUTS {largest.nuts:.5g}, or
{largest.standardized_difference:.3f} combined MCSE. Its absolute batch
standardized differences range from {lower:.3f} to {upper:.3f}; globally
Holm-adjusted batch p-values range from {p_lower:.4g} to {p_upper:.4g}.
The largest hyperparameter and regional primary absolute differences are
{hyper.standardized_difference.abs().max():.3f} and
{regional.standardized_difference.abs().max():.3f} combined MCSE.</p>
<p>Batch sensitivity: {choices}. Means use block averages; SDs use the
squared-deviation influence function; quantiles use indicator influence
functions with a density estimate over a 0.01 probability window.
The available retained counts determine each batch length.
See <a href="batch_sensitivity.csv">all batch comparisons</a>.</p>
<p>The largest saved spatial maxima are {lr['z100_mm']:.2f} mm for
LR-S-HMC and {nuts['z100_mm']:.2f} mm for NUTS, at mesh vertices
{lr['mesh_vertex']} and {nuts['mesh_vertex']}. Their contributions to the
respective centered sums of squares are
{100 * lr['fraction_centered_sum_squares']:.2f}% and
{100 * nuts['fraction_centered_sum_squares']:.2f}%. The saved states are
supported: LR-S-HMC {lr['supported']}, NUTS {nuts['supported']}. Their
target density and gradient probes enter the final Stan/JAX check.</p>
<p>Saved-array equality with raw CSV, native frozen production checkpoints,
MAP-Hessian initialization and current target identity are checked
separately. See <a href="completion_review.json">sensitivity data</a>,
<a href="target_validation.json">target checks</a>, and
<a href="../rstan_full/final_verification.json">saved-output checks</a>.
No new MCMC samples were generated by this analysis.</p>
<!-- completion-review:end -->'''
    path = OUTPUT / 'report.html'
    text = path.read_text()
    first = text.find('<!-- completion-review:start -->')
    last = text.find('<!-- completion-review:end -->')
    if first >= 0 and last > first:
        last += len('<!-- completion-review:end -->')
        text = text[:first] + section + text[last:]
    else:
        text = text.replace('<h2>Efficiency and precision</h2>',
                            section + '\n<h2>Efficiency and precision</h2>')

    path.write_text(text)


def main():
    model = load_model()
    errors, extremes, probes = [], [], []
    value_gradient = jax.jit(jax.value_and_grad(model.logtarget))

    for method in METHODS:
        print('Batch sensitivity: ' + method, flush=True)
        groups, _ = load_groups(method, model)
        for group, values in groups.items():
            errors.append(batch_errors(values, method, group))

        record, probe = inspect_extreme(method, model, value_gradient)
        extremes.append(record)
        probes.append(probe)

    errors = pd.concat(errors, ignore_index=True)
    errors.to_csv(OUTPUT / 'batch_mcse.csv', index=False)
    differences = pd.read_csv(OUTPUT / 'posterior_differences.csv')
    sensitivity = compare_batches(errors, differences)
    sensitivity.to_csv(OUTPUT / 'batch_sensitivity.csv', index=False)
    reviews = []

    for batches, frame in sensitivity.groupby('batches_per_chain'):
        hyper = frame[frame.group == 'hyperparameters']
        regional = frame[frame.group.str.startswith('regional_')]
        reviews.append(dict(batches_per_chain=int(batches),
            maximum_abs_difference=float(
                frame.batch_standardized_difference.abs().max()),
            global_holm_rejections=int((frame.batch_holm_pvalue < .05).sum()),
            hyper_maximum_abs_difference=float(
                hyper.batch_standardized_difference.abs().max()),
            regional_maximum_abs_difference=float(
                regional.batch_standardized_difference.abs().max())))

    path = OUTPUT / 'target_probes.json'
    target = json.loads(path.read_text())
    target['probes'] = [
        row for row in target['probes']
        if not row['name'].endswith('_largest_spatial_maximum')]
    target['probes'].extend(probes)
    write_json(path, target)
    path = OUTPUT / 'target_structure.json'
    structure = json.loads(path.read_text())
    structure['probes'] = len(target['probes'])
    write_json(path, structure)

    review = dict(
        batch_mcse=reviews, extremes=extremes, new_mcmc_sampling=False,
        interpretation='Batch MCSE sensitivity checks finite-run numerical '
            'consistency, not equivalence or absence of divergence bias. '
            'Quantile batches use indicator influence functions with a '
            'density estimate over a 0.01 probability window.')
    write_json(OUTPUT / 'completion_review.json', review)
    write_review(review, sensitivity, differences)
    print(json.dumps(reviews, indent=2), flush=True)
    print(json.dumps(extremes, indent=2), flush=True)


if __name__ == '__main__':
    main()
