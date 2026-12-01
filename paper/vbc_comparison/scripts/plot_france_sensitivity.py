"""Show French northern CDF sensitivity to the VBC continuation width."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.distribution_metrics import distribution_comparison


plt.rcParams['text.usetex'] = True
plt.rcParams.update({'font.family': 'serif', 'font.size': 12,
                     'legend.fontsize': 9, 'axes.titlesize': 13})
FOLDER = ROOT / 'vbc_comparison'
LABELS = {'MCMC': 'MCMC', 'MQ': 'L-MQ', 'TAYLOR_THIRD': 'L-MQ-TMC',
          'VBC_01': r'VBC: width $0.01$',
          'VBC_02': r'VBC: width $0.02$',
          'VBC_04': r'VBC: width $0.04$'}
COLORS = dict(MCMC='black', MQ='C0', TAYLOR_THIRD='C1',
              VBC_01='#005a32', VBC_02='#238b45', VBC_04='#74c476')
STYLES = dict(MCMC='-', MQ='--', TAYLOR_THIRD='-',
              VBC_01=':', VBC_02='-.', VBC_04='--')


def load_npz(path):
    with np.load(path) as saved:
        return dict(saved)


def shifted_north(shift, mask):
    shared = ROOT / 'results/France/l_mq/shared_mq'
    mu = np.load(shared / 'mu.npy', mmap_mode='r')
    scale = np.load(shared / 'scale.npy', mmap_mode='r')
    means, maxima = np.empty(len(mu)), np.empty(len(mu))
    for first in range(0, len(mu), 256):
        last = min(first + 256, len(mu))
        values = (mu[first:last, mask] + shift[mask, 0]
                  + scale[first:last, mask] * np.exp(shift[mask, 1]))
        means[first:last] = values.mean(axis=1)
        maxima[first:last] = values.max(axis=1)

    return dict(average=means, maximum=maxima)


def empirical_cdf(sample, grid):
    return np.searchsorted(np.sort(sample), grid, side='right') / len(sample)


def main():
    source = ROOT / 'results/France'
    fitted = FOLDER / 'France'
    original = load_npz(source / 'comparison/posterior_functionals.npz')
    reference = load_npz(source / 'comparison/reference_functionals.npz')
    regions = load_npz(source / 'comparison/region_masks.npz')
    column = list(regions['region_names']).index('north')
    mask = regions['masks'][column].astype(bool)
    normalizers = load_npz(source / 'l_mq/shared_mq/mq_normalizers.npz')
    samples, shifts = {}, {}
    for method in ['MCMC', 'MQ', 'TAYLOR_THIRD']:
        saved = reference if method == 'MCMC' else original
        prefix = 'regional' if method == 'MCMC' else method
        samples[method] = {name: saved[prefix + '_' + name][:, column]
                           for name in ['average', 'maximum']}

    paths = [('VBC_01', fitted / 'continuation/half_width/fit.npz'),
             ('VBC_02', fitted / 'fit.npz'),
             ('VBC_04', fitted / 'continuation/double_width/fit.npz')]
    for name, path in paths:
        shifts[name] = load_npz(path)['station_shift']
        samples[name] = shifted_north(shifts[name], mask)
    np.savez_compressed(fitted / 'sensitivity_functionals.npz',
                        **{method + '_' + functional: values
                           for method, fields in samples.items()
                           for functional, values in fields.items()})

    metrics = []
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex='col',
                              sharey='row', layout='constrained')
    for col, functional in enumerate(['average', 'maximum']):
        target = samples['MCMC'][functional]
        center, sd = target.mean(), target.std(ddof=1)
        standardized = {method: (fields[functional] - center) / sd
                         for method, fields in samples.items()}
        bounds = np.array([np.quantile(values, [.001, .999])
                           for values in standardized.values()])
        grid = np.linspace(bounds[:, 0].min() - .2,
                            bounds[:, 1].max() + .2, 2000)
        target_cdf = empirical_cdf(standardized['MCMC'], grid)
        for method, values in standardized.items():
            cdf = empirical_cdf(values, grid)
            for row in range(3):
                if row and method == 'MCMC' or row == 2 and method == 'MQ':
                    continue
                y = cdf if row == 0 else cdf - target_cdf
                axes[row, col].plot(grid, y, color=COLORS[method],
                                     linestyle=STYLES[method], linewidth=1.3,
                                     label=LABELS[method])

            exact = None
            if method in shifts and functional == 'average':
                shift = shifts[method]
                exact = (normalizers['base_mu'][mask] + shift[mask, 0]
                         + normalizers['gamma'][mask]
                         * np.exp(shift[mask, 1])).mean()
            result = distribution_comparison(
                samples[method][functional], target, exact_mean=exact)
            metrics.append(dict(method=method, functional=functional,
                                **result))

        axes[0, col].set_title('Northern ' + functional)
        axes[0, col].set_ylim(0, 1)
        for row in range(3):
            axes[row, col].grid(alpha=.12)
            if row:
                axes[row, col].axhline(0, color='.5', linewidth=.7)
        axes[2, col].set_xlabel('MCMC SD units')

    for row, label in enumerate(['CDF', r'$F-F_{\mathrm{MCMC}}$',
                                 'Corrected CDF difference']):
        axes[row, 0].set_ylabel(label)
    axes[0, 0].legend(frameon=False, loc='lower right')
    fig.suptitle('France: joint VBC continuation-width sensitivity')
    fig.text(.5, -.015, 'All VBC fits converged; GH33; penalty 1; '
             'exponential cutoff 20. Other MQ components remain fixed.',
             ha='center', va='top', fontsize=9)
    pd.DataFrame(metrics).to_csv(fitted / 'sensitivity_metrics.csv',
                                 index=False)
    for suffix in ['pdf', 'png']:
        path = FOLDER / 'figures' / ('france_continuation_cdfs.' + suffix)
        fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print('Saved French continuation CDFs and metrics.')


if __name__ == '__main__':
    main()
