"""Screen cumulative retained-draw prefixes without running the sampler."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

import numpy as np
import pandas as pd

from common import field_diagnostics, finite_stat
from lrsol_asis_gev import MCMCResult
from lrsol_asis_gev.result import ARRAY_NAMES
from paths import mcmc_case

BASE = ROOT
OUTPUT = Path(__file__).resolve().parent
KEY_NAMES = ('rho_mu', 'tau_mu', 'rho_logsigma', 'tau_logsigma', 'xi')


def summarize(table, dataset, samples, group):
    return dict(dataset=dataset, samples_per_chain=samples, group=group,
                parameters=len(table), failed=int((~table['pass']).sum()),
                max_rhat=finite_stat(table['rhat'], np.max),
                min_bulk_ess=finite_stat(table['ess_bulk'], np.min),
                min_tail_ess=finite_stat(table['ess_tail'], np.min),
                passed=bool(table['pass'].all()))


def failure_reasons(row):
    reasons = []
    if not row['finite_draws']:
        reasons.append('nonfinite draws')
    if row['stuck_chain']:
        reasons.append('stuck chain')
    if not np.isfinite(row[['rhat', 'ess_bulk', 'ess_tail',
                           'mcse_mean']].to_numpy(dtype=float)).all():
        reasons.append('nonfinite statistics')
    if row['rhat'] >= 1.01:
        reasons.append('R-hat >= 1.01')
    if row['ess_bulk'] < 400:
        reasons.append('bulk ESS < 400')
    if row['ess_tail'] < 400:
        reasons.append('tail ESS < 400')
    return '; '.join(reasons)


def screen_prefix(source, fields, samples, folder):
    """Apply LR-SOL ASIS's screens to a prefix of all five chains.

    Parameters
    ----------
    source : MCMCResult
        Saved draws, backed by read-only memory maps.
    fields : list of (chains, draws, vertices) np.ndarray
        Physical mu and log-sigma draws, in that order.
    samples : int
        Number of retained draws per chain, starting at the first draw.
    folder : pathlib.Path
        Destination for the prefix's diagnostic tables.

    Returns
    -------
    tables : dict of pandas.DataFrame
        Key parameter, sampler coordinate, and physical field diagnostics.
    """
    names = (*ARRAY_NAMES, *source.metadata.get('extra_array_names', ()))
    arrays = {name: getattr(source, name)[:, :samples] for name in names}
    metadata = deepcopy(source.metadata)
    metadata['segment_saved_draws'] = samples
    # Prefix wall timings were not recorded; omit ESS/sec from these results.
    metadata['timing'] = {}
    prefix = MCMCResult(arrays, metadata)
    sampler = prefix.diagnostics().table
    monitored = [prefix.theta, prefix.hyper_samples]
    if metadata['model']['xi']['fixed_xi'] is None:
        monitored.append(prefix.xi_samples[..., None])
    monitored.append(prefix.log_posterior[..., None])
    sampler['finite_draws'] = np.concatenate([
        np.isfinite(array).all(axis=(0, 1)) for array in monitored])

    physical = []
    for values, label in zip(fields, ('mu', 'logsigma')):
        array = values[:, :samples]
        table = field_diagnostics(array, label, np.nan)
        table = table.rename(columns={'passed': 'pass'})
        table['finite_draws'] = np.isfinite(array).all(axis=(0, 1))
        table['pass'] &= table['finite_draws'] & np.isfinite(
            table['mcse_mean'])
        physical.append(table)
    tables = dict(key_parameters=sampler.loc[
        sampler['parameter'].isin(KEY_NAMES)].copy(),
        all_sampler_parameters=sampler,
        physical_fields=pd.concat(physical, ignore_index=True))

    folder.mkdir(parents=True, exist_ok=True)
    for group, table in tables.items():
        table.drop(columns=['ess_bulk_per_second', 'ess_tail_per_second'],
                   inplace=True)
        table['failure_reasons'] = table.apply(failure_reasons, axis=1)
        table.to_csv(folder / f'{group}.csv', index=False)
    return tables


def write_report(rows, first_pass, failures, provenance):
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / 'summary.csv', index=False)
    pd.DataFrame(failures).to_csv(OUTPUT / 'failed_parameters.csv',
                                index=False)
    result = dict(first_passing_samples_per_chain=first_pass,
                  thresholds=dict(rhat_strictly_below=1.01, ess_bulk_min=400,
                                  ess_tail_min=400),
                  prefix_step=1000, summary=rows, provenance=provenance,
                  interpretation='Diagnostic screens do not prove '
                  'convergence. First pass refers to the tested grid.')
    (OUTPUT / 'results.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n')

    lines = ['LR-SOL ASIS: cumulative retained-draw convergence screens', '',
             'Use draws 1:N from each of the five chains, after the original',
             '3000 discarded burn-in iterations. No additional burn-in,',
             'thinning, adaptation, or sampling is performed.',
             'Increase N by 1000 and stop at the first passing prefix for',
             'each dataset. All sampler coordinates, natural hyperparameters,',
             'xi, log posterior, and both physical mesh fields must pass.',
             'Require rank-normalized split R-hat < 1.01 and pooled bulk',
             'and 5%/95% tail ESS >= 400; stuck/nonfinite coordinates fail.',
             'Prefix wall times are unavailable, so ESS/sec is omitted.', '',
             summary.to_string(index=False, float_format=lambda x: f'{x:.6f}'),
             '', 'First passing retained draws per chain:']
    lines.extend(f'  {dataset}: {samples}'
                 for dataset, samples in first_pass.items())
    if failures:
        lines.extend(['', 'Failed coordinates at earlier prefixes:',
                      pd.DataFrame(failures).to_string(index=False)])
    lines.extend(['', 'Finite-run screens provide evidence about mixing and',
                  'do not prove convergence. These are retrospective checks',
                  'of saved chains, not a validated automatic stopping rule.'])
    (OUTPUT / 'report.txt').write_text('\n'.join(lines) + '\n')


def main():
    rows, failures, provenance, first_pass = [], [], {}, {}
    for dataset in ('UK', 'Canada'):
        folder = mcmc_case(dataset) / 'posterior'
        source = MCMCResult.load(folder)
        if source.samples != 5000 or source.chains != 5:
            raise ValueError(f'Unexpected saved chain dimensions: {dataset}')
        fields = [np.load(folder / f'mesh_{name}.npy', mmap_mode='r')
                  for name in ('mu', 'logsigma')]
        expected = (source.chains, source.samples,
                    source.metadata['model']['mesh_vertices'])
        if any(array.shape != expected for array in fields):
            raise ValueError(f'Unexpected physical field shape: {dataset}')
        provenance[dataset] = dict(
            posterior_directory=str(folder), chains=source.chains,
            available_samples_per_chain=source.samples,
            discarded_burnin=source.metadata['production_start_iteration'],
            model_fingerprint=source.metadata['model_fingerprint'],
            metadata_sha256=hashlib.sha256(
                (folder / 'metadata.json').read_bytes()).hexdigest())

        for samples in range(1000, source.samples + 1, 1000):
            print(f'{dataset}: screening first {samples} retained draws...',
                  flush=True)
            tables = screen_prefix(source, fields, samples,
                                   OUTPUT / dataset / str(samples))
            for group, table in tables.items():
                row = summarize(table, dataset, samples, group)
                rows.append(row)
                print(row, flush=True)
                if group != 'key_parameters':
                    for record in table.loc[~table['pass']].to_dict('records'):
                        failures.append(dict(dataset=dataset,
                                             samples_per_chain=samples,
                                             group=group, **record))
            if all(table['pass'].all() for table in tables.values()):
                first_pass[dataset] = samples
            write_report(rows, first_pass, failures, provenance)
            if dataset in first_pass:
                break
    print(f'First passing prefixes: {first_pass}', flush=True)


if __name__ == '__main__':
    main()
