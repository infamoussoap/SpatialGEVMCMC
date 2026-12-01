"""Evaluate finite-pool CDF noise and interval tails for areal laws."""
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.distribution_metrics import chain_block_indices

REGIONAL = ROOT / 'experiments/regional_area_experiments'
FULL = ROOT / 'experiments/regional_full_partitions'
COUNTRIES = ['UK', 'France', 'Canada']
METHODS = ['MQ', 'TAYLOR_THIRD', 'VBC']
LABELS = dict(MQ='L-MQ', TAYLOR_THIRD='L-MQ-TMC', VBC='L-MQ-VBC')
REPLICATES, BLOCK, SEED, IID_DRAWS = 200, 250, 0, 20000


def read_json(path):
    return json.loads(path.read_text())


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_arrays(folder, country):
    complete = read_json(folder / 'complete.json')
    if not complete['complete']:
        raise ValueError('Incomplete functional draws: ' + str(folder))

    regions = read_json(folder / 'regions.json')
    summary = read_json(ROOT / 'results' / country / 'mcmc/summary.json')
    count = summary['chains'] * summary['samples_per_chain']
    assert summary['chains'] == 5

    arrays, inputs = {}, []
    for method in ['MCMC'] + METHODS:
        path = folder / method / 'area_average.npy'
        values = np.load(path, mmap_mode='r')
        expected = count if method == 'MCMC' else IID_DRAWS
        assert values.shape == (expected, len(regions))
        assert np.isfinite(values).all()
        assert complete['next_draw'][method] == expected
        arrays[method] = values
        inputs.append(path)

    inputs += [folder / name for name in ['complete.json', 'regions.json',
                                         'configuration.json']]
    inputs += [ROOT / 'results' / country / 'mcmc/summary.json']
    return regions, arrays, inputs


def make_weights(count):
    """Match evaluate.py's REFERENCE_BLOCK law and random-number order."""
    rng = np.random.default_rng(SEED)
    weights = np.empty((REPLICATES, count))
    index_hash = hashlib.sha256()
    validation = []
    for replicate in range(REPLICATES):
        left = rng.integers(count, size=IID_DRAWS)
        right = chain_block_indices(count, 5, BLOCK, rng)
        weights[replicate] = (
            np.bincount(left, minlength=count) / IID_DRAWS
            - np.bincount(right, minlength=count) / count)
        index_hash.update(left.astype('<i8', copy=False).tobytes())
        index_hash.update(right.astype('<i8', copy=False).tobytes())
        if replicate < 3:
            validation.append((left, right))

    assert np.max(abs(weights.sum(axis=1))) < 1e-14
    return weights, index_hash.hexdigest(), validation


def common_law_noise(reference, weights, validation):
    order = np.argsort(reference, kind='stable')
    ordered = reference[order]
    difference = abs(np.cumsum(weights[:, order], axis=1))
    positive_widths = np.diff(ordered) > 0
    values = (difference[:, :-1] * positive_widths).max(axis=1)

    errors = []
    for replicate, (left, right) in enumerate(validation):
        exact = ks_2samp(reference[left], reference[right],
                         method='asymp').statistic
        errors.append(abs(exact - values[replicate]))
    assert max(errors) < 5e-13
    return values, max(errors)


def tail_row(reference, sample):
    lower, upper = np.quantile(sample, [.025, .975],
                               method='inverted_cdf')
    L = float(np.mean(reference < lower))
    U = float(np.mean(reference > upper))
    content = float(np.mean((reference >= lower) & (reference <= upper)))
    assert abs(L + content + U - 1) < 1e-14
    K = float(ks_2samp(sample, reference, method='asymp').statistic)
    return dict(q025=float(lower), q975=float(upper), L=L, U=U,
                interval_content=content, K=K, lower_flag=L > .05,
                upper_flag=U > .05)


def quantity_label(country, functional, first, second=None):
    name, region_id = first['region'], first['region_id']
    if second is not None:
        name += ' - ' + second['region']
        region_id += ':' + second['region_id']
    return dict(country=country, functional=functional,
                quantity_id=functional + ':' + region_id,
                quantity=name, region_id=region_id)


def country_quantities(country):
    folder = REGIONAL / 'outputs/UK' if country == 'UK' else (
        FULL / 'outputs' / country)
    regions, arrays, inputs = load_arrays(folder, country)
    quantities = []
    for index, region in enumerate(regions):
        label = quantity_label(country, 'area_average', region)
        values = {method: array[:, index] for method, array in arrays.items()}
        quantities.append((label, values))

    detailed_folder = REGIONAL / 'outputs' / country
    detailed_regions, detailed, paths = load_arrays(detailed_folder, country)
    inputs += paths
    for left, right in combinations(range(len(detailed_regions)), 2):
        label = quantity_label(country, 'contrast', detailed_regions[left],
                                detailed_regions[right])
        values = {method: array[:, left] - array[:, right]
                  for method, array in detailed.items()}
        quantities.append((label, values))

    return quantities, sorted(set(inputs))


def tex_escape(value):
    return (value.replace('&', r'\&').replace('%', r'\%')
            .replace('_', r'\_').replace('’', "'")
            .replace('ô', r'\^o').replace('Î', r'\^I')
            .replace('é', r"\'e"))


def write_tables(tails, benchmarks):
    lines = [r'\begin{table}[p]', r'\centering\small',
        r'\caption{Areal CDF discrepancies and central 95\% finite-pool '
        r'benchmarks. Each benchmark uses 200 independent replicate pairs '
        r'of 20,000 IID rows from the pooled MCMC reference and a '
        r'within-chain circular-block resample of all retained reference '
        r'rows (block length 250). These conditional simulation-noise '
        r'ranges are not tests of posterior truth.}',
        r'\label{tab:areal-noise}',
        r'\begin{tabular}{lrr}', r'\toprule',
        r'Region or contrast & TMC $K$ & Benchmark interval \\',
        r'\midrule']
    for country in COUNTRIES:
        for functional in ['area_average', 'contrast']:
            label = 'area averages' if functional == 'area_average' else (
                'paired contrasts')
            lines += [r'\multicolumn{3}{l}{\textbf{' + country + ': '
                        + label + r'}} \\']
            rows = benchmarks[(benchmarks.country == country)
                & (benchmarks.functional == functional)
                & (benchmarks.method == 'TAYLOR_THIRD')]
            for _, row in rows.iterrows():
                name = tex_escape(row['quantity'])
                interval = f"$[{row.null_q025:.3f},{row.null_q975:.3f}]$"
                lines += [f'{name} & {row.observed_K:.3f} & {interval}'
                          + r' \\']
            lines += [r'\midrule']
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}', r'\end{table}']
    (HERE / 'areal_noise.tex').write_text('\n'.join(lines) + '\n')

    lines = [r'\begin{table}[p]', r'\centering\small',
        r'\caption{Reference tail contents outside the empirical central '
        r'95\% intervals of the areal approximations. '
        r'$L=\Pr_{\mathrm{MCMC}}(Y<q_{.025})$ and '
        r'$U=\Pr_{\mathrm{MCMC}}(Y>q_{.975})$ use strict inequalities '
        r'and inverse-empirical-CDF quantiles; unlike $D$ and $S$, '
        r'these quantities require no finite posterior moments.}',
        r'\label{tab:areal-tails}',
        r'\begin{tabular}{lrrrrrr}', r'\toprule',
        r'& \multicolumn{2}{c}{L-MQ} & \multicolumn{2}{c}{L-MQ-TMC} '
        r'& \multicolumn{2}{c}{L-MQ-VBC} \\',
        r'Region or contrast & $L$ & $U$ & $L$ & $U$ & $L$ & $U$ \\',
        r'\midrule']
    for country in COUNTRIES:
        for functional in ['area_average', 'contrast']:
            label = 'area averages' if functional == 'area_average' else (
                'paired contrasts')
            lines += [r'\multicolumn{7}{l}{\textbf{' + country + ': '
                        + label + r'}} \\']
            rows = tails[(tails.country == country)
                         & (tails.functional == functional)]
            for quantity in rows.quantity_id.drop_duplicates():
                group = rows[rows.quantity_id == quantity].set_index('method')
                name = tex_escape(group.iloc[0]['quantity'])
                values = []
                for method in METHODS:
                    row = group.loc[method]
                    values += [f'{row.L:.3f}', f'{row.U:.3f}']
                lines += [' & '.join([name] + values) + r' \\']
            lines += [r'\midrule']
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}', r'\end{table}']
    (HERE / 'areal_tails.tex').write_text('\n'.join(lines) + '\n')


def main():
    tail_rows, benchmark_rows, inputs, arrays, designs = [], [], [], {}, {}
    largest_error = 0.
    for country in COUNTRIES:
        quantities, paths = country_quantities(country)
        inputs += paths
        count = len(quantities[0][1]['MCMC'])
        weights, index_hash, validation = make_weights(count)
        designs[country] = dict(reference_rows=count, chains=5,
            retained_per_chain=count // 5, index_sha256=index_hash)

        for label, values in quantities:
            reference = values['MCMC']
            noise, error = common_law_noise(reference, weights, validation)
            largest_error = max(error, largest_error)
            arrays[country + ':' + label['quantity_id']] = noise
            lower, upper = np.quantile(noise, [.025, .975])
            for method in METHODS:
                row = dict(label, method=method,
                           **tail_row(reference, values[method]))
                tail_rows.append(row)
                benchmark_rows.append(dict(label, method=method,
                    observed_K=row['K'], null_q025=float(lower),
                    null_q975=float(upper), null_mean=float(noise.mean()),
                    null_median=float(np.median(noise)),
                    null_sd=float(noise.std(ddof=1)),
                    observed_above_range=bool(row['K'] > upper),
                    null_fraction_ge_observed=float(
                        np.mean(noise >= row['K']))))
            print(country, label['quantity_id'], 'done', flush=True)

    tails, benchmarks = pd.DataFrame(tail_rows), pd.DataFrame(benchmark_rows)
    assert len(tails) == len(benchmarks) == 31 * 3
    counts = tails.drop_duplicates('quantity_id').functional.value_counts()
    assert counts.to_dict() == dict(area_average=23, contrast=8)
    tails.to_csv(HERE / 'tail_contents.csv', index=False)
    benchmarks.to_csv(HERE / 'common_law_benchmarks.csv', index=False)
    np.savez_compressed(HERE / 'common_law_replicates.npz', **arrays)
    write_tables(tails, benchmarks)

    outputs = [HERE / name for name in ['tail_contents.csv',
        'common_law_benchmarks.csv', 'common_law_replicates.npz',
        'areal_noise.tex', 'areal_tails.tex']]
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        seed=SEED, replicates=REPLICATES, circular_block_length=BLOCK,
        IID_pooled_reference_rows=IID_DRAWS, country_designs=designs,
        block_length_selection='Fixed at the existing station-set '
            'benchmark value 250; not selected using these results.',
        resampling='Independent IID left sample and within-chain circular '
            'block right sample, shared across country functionals.',
        scope='Simulation noise conditional on saved finite reference. '
            'Not a test of posterior truth; shared-chain bias unassessed.',
        benchmark_source_sha256=file_hash(
            ROOT / 'results/scripts/evaluate.py'),
        resampler_source_sha256=file_hash(
            ROOT / 'package/_shared/distribution_metrics.py'),
        numpy_version=np.__version__,
        quantiles='inverted_cdf', strict_tail_inequalities=True,
        normalization_moments_used=False, no_MCMC_refit=True,
        distinct_area_averages=23, distinct_detailed_contrasts=8,
        maximum_K_validation_error=largest_error,
        inputs={str(path.relative_to(ROOT)): file_hash(path)
                for path in sorted(set(inputs))},
        outputs={path.name: file_hash(path) for path in outputs},
        source_sha256=file_hash(Path(__file__)))
    (HERE / 'provenance.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
