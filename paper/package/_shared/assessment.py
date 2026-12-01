"""Physical-field summaries and the paper's finite-run MCMC screens."""
import json
from pathlib import Path
import warnings

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr


def physical_fields(output, model, result):
    output = Path(output)
    shape = (result.chains, result.samples, model.n_vertices)
    arrays = [np.lib.format.open_memmap(output / 'posterior' / f'{name}.npy',
        mode='w+', dtype=float, shape=shape)
        for name in ['mesh_mu', 'mesh_logsigma']]
    flat = [array.reshape(-1, model.n_vertices) for array in arrays]
    for first, stop, mu, eta, _ in result.iter_predictors(
            model, on_mesh=True, batch_size=128):
        flat[0][first:stop], flat[1][first:stop] = mu, eta

    for array in arrays:
        array.flush()

    return arrays


def field_diagnostics(values, label, chunk_size=64):
    rows = []
    for first in range(0, values.shape[-1], chunk_size):
        array = np.asarray(values[..., first:first + chunk_size])
        data = xr.Dataset({'value': (('chain', 'draw', 'coordinate'), array)})
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rhat = np.asarray(az.rhat(data, method='rank')['value'])
            bulk = np.asarray(az.ess(data, method='bulk')['value'])
            tail = np.asarray(az.ess(data, method='tail')['value'])

        mean = array.mean(axis=(0, 1))
        sd = array.std(axis=(0, 1), ddof=1)
        for index in range(array.shape[-1]):
            stuck = bool(np.any(np.ptp(array[..., index], axis=1) == 0))
            finite = bool(np.isfinite([rhat[index], bulk[index],
                                       tail[index]]).all())
            passed = bool(finite and not stuck and rhat[index] < 1.01
                          and min(bulk[index], tail[index]) >= 400)
            rows.append(dict(field=label, vertex=first + index,
                mean=float(mean[index]), sd=float(sd[index]),
                rhat=float(rhat[index]), ess_bulk=float(bulk[index]),
                ess_tail=float(tail[index]), passed=passed,
                stuck_chain=stuck))

    return pd.DataFrame(rows)


def assess_mcmc(output, model, result):
    output = Path(output)
    report = result.diagnostics(model=model, save_to=output / 'diagnostics')
    fields = physical_fields(output, model, result)
    physical = pd.concat([field_diagnostics(array, name)
        for array, name in zip(fields, ['mu', 'logsigma'])], ignore_index=True)
    physical.to_csv(output / 'field_diagnostics.csv', index=False)
    summary = dict(complete=bool(result.metadata['complete']),
        retained_per_chain=result.samples, chains=result.chains,
        all_sampler_parameters_pass=bool(report.screen['pass']),
        all_physical_fields_pass=bool(physical.passed.all()),
        failed_physical_fields=int((~physical.passed).sum()),
        rhat_limit_strict=1.01, minimum_bulk_and_tail_ess=400,
        timing=result.metadata['timing'],
        interpretation='Finite-run diagnostic screens, not convergence proof')
    (output / 'completion_verification.json').write_text(
        json.dumps(summary, indent=2) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return summary
