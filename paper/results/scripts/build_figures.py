"""Build plots and aggregate statistics from fresh experiment evaluations."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams['font.family'] = 'serif'


plt.rcParams['text.usetex'] = True


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.paths import target_paths


def save_figure(figure, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ['pdf', 'png']:
        figure.savefig(folder / f'{name}.{extension}', dpi=200,
                        bbox_inches='tight')

    plt.close(figure)


def build_case(dataset):
    case = target_paths(ROOT, dataset)['case']
    comparison = case / 'comparison'
    if not (comparison / 'evaluation_complete.json').is_file():
        raise FileNotFoundError(f'Run evaluate.py for {dataset} first')

    folder = ROOT / 'results/plots' / dataset
    means = {}
    for method in ['MQ', 'TAYLOR_THIRD']:
        means[method] = pd.read_csv(
            comparison / f'{method}_station_accuracy.csv')

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    for axis, field in zip(axes, ['mu', 'eta', 'return']):
        for method, label, color in [('MQ', 'L-MQ', 'C0'),
                                     ('TAYLOR_THIRD', 'L-MQ-TMC', 'C1')]:
            values = means[method][field + '_standardized_error'].to_numpy()
            axis.hist(values, bins=40, histtype='step', density=True,
                       linewidth=1.5, color=color, label=label)

        axis.axvline(0, color='black', linewidth=.6)
        axis.set_xlabel(field + ' mean error / MCMC SD')
        axis.set_ylabel('Density')

    axes[0].legend(frameon=False)
    fig.suptitle(f'{dataset}: posterior mean errors')
    save_figure(fig, folder, 'station_mean_errors')

    with np.load(comparison / 'posterior_functionals.npz') as saved:
        functionals = dict(saved)
    with np.load(comparison / 'reference_functionals.npz') as saved:
        reference = dict(saved)

    names = list(functionals['region_names'].astype(str))
    column = names.index('north')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for axis, functional in zip(axes, ['average', 'maximum']):
        values = [('MCMC', reference['regional_' + functional][:, column],
                   'black')]
        values += [(label, functionals[method + '_' + functional][:, column],
                    color) for method, label, color in [
                        ('MQ', 'L-MQ', 'C0'),
                        ('TAYLOR_THIRD', 'L-MQ-TMC', 'C1')]]
        for label, sample, color in values:
            sample = np.sort(sample)
            axis.plot(sample, np.arange(1, len(sample) + 1) / len(sample),
                       label=label, color=color, linewidth=1.3)

        axis.set_xlabel('Northern ' + functional + ' of station return levels')
        axis.set_ylabel('Posterior cumulative probability')

    axes[0].legend(frameon=False)
    save_figure(fig, folder, 'northern_functionals')
    return pd.read_csv(comparison / 'regional_accuracy.csv'), means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', default=[
        'UK', 'France', 'Canada'])
    args = parser.parse_args()
    regions, station = [], []
    for dataset in args.datasets:
        regional, means = build_case(dataset)
        regions.append(regional)
        for method, frame in means.items():
            station.append(dict(dataset=dataset, method=method,
                stations=len(frame), **{field + '_mean_mae': float(
                    frame[field + '_standardized_error'].abs().mean())
                    for field in ['mu', 'eta', 'return']}))

    statistics = ROOT / 'results/statistics'
    statistics.mkdir(exist_ok=True)
    pd.concat(regions, ignore_index=True).to_csv(
        statistics / 'regional_accuracy.csv', index=False)
    pd.DataFrame(station).to_csv(statistics / 'station_summary.csv',
                                index=False)
    (statistics / 'fresh_run_summary.json').write_text(json.dumps(
        dict(datasets=args.datasets, original_results_copied=False),
        indent=2) + '\n')


if __name__ == '__main__':
    main()
