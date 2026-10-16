"""Summarize both MCMC fits, ESS/R-hat distributions, and fit timings."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import write_json
from paths import laplace_case, mcmc_case


def main():
    rows, keys, timings, summaries = [], [], [], {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for i, dataset in enumerate(('UK', 'Canada')):
        case = mcmc_case(dataset)
        summary = json.loads((case / 'summary.json').read_text())
        summaries[dataset] = summary
        for group in ('key_parameters', 'all_sampler_parameters',
                      'physical_fields'):
            rows.append(dict(dataset=dataset, group=group, **summary[group]))
        key = pd.read_csv(case / 'key_parameter_diagnostics.csv')
        key.insert(0, 'dataset', dataset)
        keys.append(key)
        timings.append(dict(dataset=dataset, method='MCMC',
                            **summary['timing']))
        approximate = json.loads((laplace_case(dataset)
                                  / 'summary.json').read_text())
        timings.append(dict(dataset=dataset, method='SpatialGEV',
                            **approximate['timing']))
        fields = pd.read_csv(case / 'field_diagnostics.csv')
        sampler = pd.read_csv(case / 'diagnostics/diagnostics.csv')
        for values, label, color in ((sampler, 'Sampler', 'C0'),
                                     (fields, 'Physical fields', 'C1')):
            rank = (np.arange(len(values)) + 1) / len(values)
            axes[i, 0].plot(np.sort(values.rhat), rank, label=label,
                            color=color)
            axes[i, 1].plot(np.sort(values.ess_bulk), rank, label=label,
                            color=color)
            axes[i, 1].plot(np.sort(values.ess_tail), rank, color=color,
                            linestyle=':', label=f'{label}: tail')
        axes[i, 0].axvline(1.01, color='black', linestyle='--', linewidth=1)
        axes[i, 0].set(xlabel='Rank-normalized split R-hat',
                       ylabel='Fraction of coordinates',
                       title=f'{dataset}: R-hat')
        axes[i, 1].axvline(400, color='black', linestyle='--', linewidth=1)
        axes[i, 1].set(xlabel='Effective sample size', xscale='log',
                       ylabel='Fraction of coordinates',
                       title=f'{dataset}: bulk (solid) and tail (dotted) ESS')
        axes[i, 1].legend(fontsize=8)
    fig.suptitle('Median-reference LR-SOL ASIS\n'
                 '5 chains x 5000 retained; 3000 burn-in; 6 steps; 90° cap')
    fig.savefig(ROOT / 'diagnostics.png', dpi=170)
    plt.close(fig)
    table = pd.DataFrame(rows)
    key_table = pd.concat(keys, ignore_index=True)
    table.to_csv(ROOT / 'comparison.csv', index=False)
    key_table.to_csv(ROOT / 'key_parameter_comparison.csv', index=False)
    pd.DataFrame(timings).to_csv(ROOT / 'timing.csv', index=False)
    write_json(ROOT / 'results.json', summaries)
    lines = [
        'Median-reference LR-SOL ASIS: six steps and 90-degree angle caps',
        'Five chains, 3000 burn-in iterations and 5000 retained draws each.',
        'Reference updates at 1000/2000; angles freeze at 2500.',
        'R-hat < 1.01 and bulk/tail ESS >= 400 are diagnostic screens.',
        'Finite-run screens do not prove convergence.',
        'ESS/sec uses pooled ESS / five-chain sampling wall time.', '',
        table.to_string(index=False), '',
        key_table.to_string(index=False), '',
        pd.DataFrame(timings).to_string(index=False)]
    (ROOT / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
