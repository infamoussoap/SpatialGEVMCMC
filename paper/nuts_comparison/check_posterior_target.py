"""Check common-target constants and export saved-state Stan/JAX probes."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / 'comparison'
METHODS = {'LR_SOL': 'mcmc', 'NUTS': 'rstan_full'}
sys.path.insert(0, str(ROOT))

from nuts_comparison.model import load_model


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    OUTPUT.mkdir(exist_ok=True)
    model = load_model()
    stan = json.loads((HERE / 'stan_data.json').read_text())
    n = model.n_vertices
    np.testing.assert_array_equal(stan['y'], model.data.values)
    np.testing.assert_array_equal(stan['station'],
                                   model.data.station_index + 1)
    np.testing.assert_array_equal(stan['eigenvalues'], model.spde.eigenvalues)
    np.testing.assert_allclose(stan['station_modes'],
                               model.B @ model.spde.modes, atol=1e-14)
    np.testing.assert_array_equal(stan['offsets'], model.intercepts)
    priors = [model.mu_prior, model.logsigma_prior]
    np.testing.assert_array_equal(stan['range_rate'],
                                   [p.range_rate for p in priors])
    np.testing.assert_array_equal(stan['sd_rate'],
                                   [p.sd_rate for p in priors])
    xi = model.xi_config
    assert stan['xi_max'] == xi.xi_max
    assert stan['zeta_mean'] == xi.zeta_prior_mean
    assert stan['zeta_sd'] == xi.zeta_prior_sd

    covariance_errors = []
    for rho, tau in [(40., .3), (80., 8.), (300., 15.)]:
        F = model.spde.covariance_factor(rho, tau)
        Q = model.spde.precision(rho, tau).toarray()
        error = float(abs(Q @ (F @ F.T) - np.eye(n)).max())
        if error > 1e-8:
            raise ValueError('The full modal covariance and FEM Q disagree')

        covariance_errors.append(dict(rho=rho, tau=tau, maximum_error=error))

    probes = json.loads((HERE / 'stan_validation.json').read_text())['probes']
    value_gradient = jax.jit(jax.value_and_grad(model.logtarget))
    rng = np.random.default_rng(0)
    fingerprints = {}
    for method, source in METHODS.items():
        folder = HERE / source
        summary = json.loads((folder / 'summary.json').read_text())
        fingerprints[method] = summary['convergence'].get(
            'model_fingerprint', summary.get('model_fingerprint'))
        theta = np.load(folder / 'posterior/theta.npy', mmap_mode='r')
        for chain in range(theta.shape[0]):
            indices = [int(rng.integers(theta.shape[1])), theta.shape[1] - 1]
            indices += [int(np.argmax(theta[chain, :, -4])),
                        int(np.argmax(theta[chain, :, -3]))]
            for draw in dict.fromkeys(indices):
                q = np.asarray(theta[chain, draw])
                value, gradient = value_gradient(jnp.asarray(q))
                if not np.isfinite(float(value)):
                    raise ValueError('A retained state is outside support')

                probes.append(dict(name=f'{method}_chain{chain + 1}_{draw}',
                    q=q.tolist(), supported=True, log_density=float(value),
                    gradient=np.asarray(gradient).tolist()))

    lr_meta = json.loads((HERE / 'mcmc/posterior/metadata.json').read_text())
    fingerprints['LR_SOL'] = lr_meta['model_fingerprint']
    if any(value != model.fingerprint for value in fingerprints.values()):
        raise ValueError('The saved posterior targets differ')

    sources = ['mesh.npz', 'data.npz', 'station_matrix.npz',
               'configuration.json', 'spatial_gev.stan', 'stan_data.json']
    hashes = {}
    for name in sources:
        with (HERE / name).open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()

    write_json(OUTPUT / 'target_probes.json', dict(probes=probes))
    write_json(OUTPUT / 'target_structure.json', dict(
        passed=True, dimension=model.dim, vertices=n,
        stations=model.n_stations, observations=len(model.data.values),
        model_fingerprint=model.fingerprint,
        methods=METHODS,
        data_projection_offsets_and_priors_match=True,
        fem_covariance_checks=covariance_errors, source_sha256=hashes,
        noncentered_parameters='z_mu, z_logsigma, zeta, four log hyperparameters',
        probes=len(probes)))
    print(f'Exported {len(probes)} probes; target structure and FEM checks pass.')


if __name__ == '__main__':
    main()
