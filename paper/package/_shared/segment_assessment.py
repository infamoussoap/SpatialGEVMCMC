"""Original diagnostic helpers used by the segmented Canada run."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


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


def plot_traces(case, model, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'

    values = list(result.hyperparameters.items()) + [('xi', result.xi_samples)]
    labels = dict(rho_mu=r'$\rho_\mu$', tau_mu=r'$\tau_\mu$',
        rho_logsigma=r'$\rho_\eta$', tau_logsigma=r'$\tau_\eta$',
        xi=r'$\xi$')
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), layout='constrained')
    for axis, (name, array) in zip(axes.flat, values):
        for chain in range(result.chains):
            axis.plot(np.arange(1, result.samples + 1), array[chain],
                      linewidth=.45, alpha=.7, label=f'Chain {chain+1}')
        axis.set_title(labels.get(name, name.replace('_', r'\_')))
        axis.set_xlabel('Retained iteration')
    axes.flat[len(values)].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[len(values)].legend(handles, labels, loc='center', frameon=False)
    fig.suptitle('LR-S-HMC posterior traces', y=1.015)
    fig.savefig(case / 'parameter_traces.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
