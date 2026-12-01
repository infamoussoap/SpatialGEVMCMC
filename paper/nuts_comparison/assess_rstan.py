"""Apply the UK diagnostic screens to completed rstan chain segments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from nuts_comparison.model import load_model
from package._shared.segment_assessment import (
    diagnostic_summary, field_diagnostics, write_json)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def resolve_input(folder, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (folder / path).resolve()


def read_chain(path, warmup, samples):
    table = pd.read_csv(path, comment='#', float_precision='round_trip')
    table.columns = [re.sub(r'^(z_mu|z_logsigma|log_hyper)\.(\d+)$',
                            r'\1[\2]', name.strip())
                     for name in table.columns]
    if len(table) != warmup + samples:
        raise ValueError(f'Expected {warmup + samples} rows in {path}; '
                         f'found {len(table)}')
    if table.columns.duplicated().any():
        raise ValueError('Duplicate Stan CSV parameter columns')

    return table.iloc[warmup:].reset_index(drop=True)


def load_chains(manifest, folder):
    chains = int(manifest['chains'])
    tables = [[] for _ in range(chains)]
    sources = {}
    total = 0
    for segment in manifest['segments']:
        files = segment['chain_files']
        if len(files) != chains:
            raise ValueError('Each segment must contain every chain')

        samples = int(segment['samples'])
        warmup = int(segment.get('csv_warmup_rows', segment.get('warmup', 0)))
        if samples < 1 or warmup < 0:
            raise ValueError('Invalid segment sample or warmup count')

        for chain, filename in enumerate(files):
            path = resolve_input(folder, filename)
            if not path.exists() and segment.get('directory'):
                path = resolve_input(folder / segment['directory'], filename)

            table = read_chain(path, warmup, samples)
            tables[chain].append(table)
            sources[str(path)] = file_hash(path)

        total += samples

    if chains < 2 or total < 4:
        raise ValueError('R-hat requires two chains and four retained draws')

    return [pd.concat(parts, ignore_index=True) for parts in tables], sources


def checked_diagnostics(values, names, seconds):
    table = field_diagnostics(values, 'coordinate', seconds, chunk_size=32)
    table['parameter'] = names
    table['finite_draws'] = np.isfinite(values).all(axis=(0, 1))
    table['passed'] &= table.finite_draws & np.isfinite(table.mcse_mean)
    return table


def finite_float(value):
    return float(value) if np.isfinite(value) else None


def nuts_diagnostics(tables, maximum_depth):
    rows = []
    required = ['divergent__', 'treedepth__', 'n_leapfrog__',
                'accept_stat__', 'energy__', 'stepsize__']
    for chain, table in enumerate(tables, 1):
        missing = set(required) - set(table.columns)
        if missing:
            raise ValueError(f'Missing Stan diagnostics: {sorted(missing)}')

        energy = table.energy__.to_numpy()
        variance = np.var(energy, ddof=1)
        bfmi = (np.mean(np.diff(energy)**2) / variance
                if variance > 0 else np.nan)
        rows.append(dict(chain=chain, iterations=len(table),
            divergences=int(table.divergent__.sum()),
            tree_depth_limit_hits=int(
                (table.treedepth__ >= maximum_depth).sum()),
            maximum_tree_depth=int(table.treedepth__.max()),
            mean_leapfrog_steps=finite_float(table.n_leapfrog__.mean()),
            mean_acceptance=finite_float(table.accept_stat__.mean()),
            final_step_size=finite_float(table.stepsize__.iloc[-1]),
            energy_bfmi=finite_float(bfmi)))

    divergences = sum(row['divergences'] for row in rows)
    depth_hits = sum(row['tree_depth_limit_hits'] for row in rows)
    bfmi_ok = all(row['energy_bfmi'] is not None
                  and row['energy_bfmi'] >= 0.3 for row in rows)
    return dict(by_chain=rows, divergences=divergences,
        tree_depth_limit_hits=depth_hits, maximum_tree_depth=maximum_depth,
        sampler_diagnostics_acceptable=(
            divergences == 0 and depth_hits == 0 and bfmi_ok),
        all_chains_energy_bfmi_at_least_0_3=bfmi_ok,
        interpretation=('NUTS warnings are reported separately from the '
                        'UK R-hat and ESS stopping criterion.'))


def assess_manifest(path):
    """Assess all committed retained draws without resampling or thinning.

    Parameters
    ----------
    path : str or pathlib.Path
        JSON manifest containing chain CSV paths for completed segments.

    Returns
    -------
    summary : dict
        UK diagnostic-screen result and separate NUTS health diagnostics.
    """
    started = time.perf_counter()
    path = Path(path).resolve()
    folder = path.parent
    manifest = json.loads(path.read_text())
    tables, hashes = load_chains(manifest, folder)
    chains, samples = len(tables), len(tables[0])
    model = load_model()
    expected = manifest.get('model_fingerprint')
    if expected and expected != model.fingerprint:
        raise ValueError('The rstan manifest and local model differ')

    n = model.n_vertices
    names = [f'z_mu[{i}]' for i in range(1, n + 1)]
    names += [f'z_logsigma[{i}]' for i in range(1, n + 1)]
    names += ['zeta'] + [f'log_hyper[{i}]' for i in range(1, 5)]
    for table in tables:
        missing = set(names + ['lp__']) - set(table.columns)
        if missing:
            raise ValueError(f'Missing posterior columns: {sorted(missing)}')

    theta = np.stack([table[names].to_numpy() for table in tables])
    hyper = np.exp(theta[..., -4:])
    xi = model.xi_config.xi_max * np.tanh(theta[..., 2 * n])
    log_posterior = np.stack([table.lp__.to_numpy() for table in tables])
    seconds = manifest.get('sampling_wall_s')
    seconds = float(seconds) if seconds is not None else np.nan
    if seconds <= 0:
        raise ValueError('Sampling wall time must be positive when supplied')

    posterior = folder / 'posterior'
    posterior.mkdir(parents=True, exist_ok=True)
    arrays = [('theta', theta), ('hyper_samples', hyper), ('xi_samples', xi),
              ('log_posterior', log_posterior)]
    for name, values in arrays:
        np.save(posterior / f'{name}.npy', values)

    sampler_names = names + ['rho_mu', 'tau_mu', 'rho_logsigma',
                              'tau_logsigma', 'xi', 'logposterior']
    sampler_values = np.concatenate((theta, hyper, xi[..., None],
                                      log_posterior[..., None]), axis=2)
    sampler = checked_diagnostics(sampler_values, sampler_names, seconds)
    fields = []
    log_eigenvalues = np.full(n, -np.inf)
    positive = model.spde.eigenvalues > 0
    log_eigenvalues[positive] = np.log(model.spde.eigenvalues[positive])
    for block, label in enumerate(['mu', 'logsigma']):
        log_kappa = 0.5 * np.log(8) - theta[..., -4 + 2 * block]
        log_tau = theta[..., -3 + 2 * block]
        amplitudes = np.exp(0.5 * np.log(4 * np.pi) + log_tau[..., None]
            + log_kappa[..., None] - np.logaddexp(
                2 * log_kappa[..., None], log_eigenvalues))
        coefficients = theta[..., block * n:(block + 1) * n] * amplitudes
        values = coefficients @ model.spde.modes.T + model.intercepts[block]
        np.save(posterior / f'mesh_{label}.npy', values)
        field_names = [f'{label}[{i}]' for i in range(n)]
        fields.append(checked_diagnostics(values, field_names, seconds))

    physical = pd.concat(fields, ignore_index=True)
    nuts = nuts_diagnostics(tables, int(manifest.get('max_treedepth', 10)))
    output = folder / 'convergence' / str(samples)
    output.mkdir(parents=True, exist_ok=True)
    sampler.to_csv(output / 'sampler_diagnostics.csv', index=False)
    physical.to_csv(output / 'field_diagnostics.csv', index=False)
    key = sampler.loc[sampler.parameter.isin(sampler_names[-6:-1])]
    key.to_csv(output / 'key_parameter_diagnostics.csv', index=False)
    all_passed = bool(sampler.passed.all() and physical.passed.all())
    summary = dict(samples_per_chain=samples, chains=chains,
        retained_draws=chains * samples, passed=all_passed,
        diagnostic_screen_passed=all_passed,
        all_sampler_parameters=diagnostic_summary(sampler, 'passed'),
        physical_fields=diagnostic_summary(physical, 'passed'),
        key_parameters=diagnostic_summary(key, 'passed'),
        thresholds=dict(rhat_strictly_below=1.01, ess_bulk_min=400,
                        ess_tail_min=400),
        nuts=nuts, model_fingerprint=model.fingerprint,
        assessment_seconds=time.perf_counter() - started,
        source_csv_sha256=hashes,
        interpretation=('Same finite-run R-hat and ESS screens as the UK '
                        'experiment; passing does not prove convergence. '
                        'NUTS-specific warnings are recorded separately.'))
    write_json(output / 'summary.json', summary)
    write_json(posterior / 'metadata.json', dict(
        chains=chains, retained_per_chain=samples, dimension=model.dim,
        model_fingerprint=model.fingerprint, manifest=str(path),
        parameter_names=names, summary=str(output / 'summary.json'),
        arrays=['theta', 'hyper_samples', 'xi_samples', 'log_posterior',
                'mesh_mu', 'mesh_logsigma'],
        note='NumPy arrays; this is not a package.mcmc checkpoint.'))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    print(json.dumps(assess_manifest(args.manifest), indent=2), flush=True)


if __name__ == '__main__':
    main()
