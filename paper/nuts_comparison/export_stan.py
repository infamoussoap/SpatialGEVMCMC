"""Export the exact local model and density probes for the rstan trial."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from nuts_comparison.model import load_model


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    started = time.perf_counter()
    model = load_model()
    n = model.n_vertices
    priors = [model.mu_prior, model.logsigma_prior]
    xi = model.xi_config
    data = dict(M=n, S=model.n_stations, L=len(model.data.values),
        station_modes=(model.B @ model.spde.modes).tolist(),
        eigenvalues=model.spde.eigenvalues.tolist(),
        y=model.data.values.tolist(),
        station=(model.data.station_index + 1).tolist(),
        offsets=list(model.intercepts),
        range_rate=[prior.range_rate for prior in priors],
        sd_rate=[prior.sd_rate for prior in priors],
        xi_max=xi.xi_max, zeta_mean=xi.zeta_prior_mean,
        zeta_sd=xi.zeta_prior_sd)
    write_json(HERE / 'stan_data.json', data)

    initial = model.initial_theta()
    write_json(HERE / 'stan_initial.json', dict(
        z_mu=initial[:n].tolist(), z_logsigma=initial[n:2 * n].tolist(),
        zeta=float(initial[2 * n]), log_hyper=initial[-4:].tolist()))

    rng = np.random.default_rng(0)
    probes = []
    gradient = jax.jit(jax.grad(model.logtarget))
    for index, zeta in enumerate([0.0, 0.1, -0.1, 0.025]):
        q = initial.copy()
        if index:
            q += rng.normal(size=model.dim) * 0.02

        q[2 * n] = zeta
        value = float(model.logtarget(jnp.asarray(q)))
        if not np.isfinite(value):
            raise ValueError('A validation probe is outside GEV support')

        grad = np.asarray(gradient(jnp.asarray(q)))
        if not np.isfinite(grad).all():
            raise ValueError('Nonfinite density gradient at a probe')

        probes.append(dict(name=f'supported_{index}', q=q.tolist(),
            supported=True, log_density=value, gradient=grad.tolist()))

    q = initial.copy()
    q[2 * n] = -4.0
    if np.isfinite(float(model.logtarget(jnp.asarray(q)))):
        raise ValueError('The outside-support probe was unexpectedly valid')

    probes.append(dict(name='outside_support', q=q.tolist(), supported=False,
                        log_density=None, gradient=None))
    write_json(HERE / 'stan_validation.json', dict(probes=probes))

    paths = ['mesh.npz', 'data.npz', 'station_matrix.npz',
             'configuration.json', 'spatial_gev.stan']
    hashes = {}
    for name in paths:
        with (HERE / name).open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()

    report = dict(dimension=model.dim, vertices=n, stations=model.n_stations,
        observations=len(model.data.values),
        model_fingerprint=model.fingerprint,
        setup_and_export_s=time.perf_counter() - started,
        parameterization='All SPDE modal innovations, noncentered',
        full_modal_basis=True, priors_and_likelihood_unchanged=True,
        initial_state='Supported package.mcmc initial_theta; no fitted start',
        source_sha256=hashes)
    write_json(HERE / 'stan_export_metadata.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
