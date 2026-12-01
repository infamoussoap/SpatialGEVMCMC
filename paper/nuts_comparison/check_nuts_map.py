"""Independently verify the Stan MAP Hessian and Appendix C inverse metric."""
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
sys.path.insert(0, str(HERE.parent))

from nuts_comparison.model import load_model


def main():
    folder = HERE / 'rstan_full/preconditioning'
    saved = json.loads((folder / 'map.json').read_text())
    config = json.loads((HERE / 'rstan_full/configuration.json').read_text())
    model = load_model()
    q = np.asarray(saved['unconstrained_map'])
    if config['preconditioning']['method'] == 'map_identity':
        value, gradient = jax.jit(jax.value_and_grad(model.logtarget))(
            jnp.asarray(q))
        expected = np.asarray(saved['gradient'])
        error = float(np.max(abs(np.asarray(gradient) - expected)
                             / (1 + abs(expected))))
        if error >= 1e-7:
            raise ValueError('Stan and JAX MAP gradients differ')

        np.testing.assert_array_equal(saved['inv_metric'], np.eye(205))
        initial = saved['initial']
        initial_q = np.concatenate((initial['z_mu'], initial['z_logsigma'],
            np.atleast_1d(initial['zeta']), initial['log_hyper']))
        np.testing.assert_array_equal(initial_q, q)
        result = dict(passed=True, model_fingerprint=model.fingerprint,
            method='map_identity', dimension=205,
            maximum_scaled_gradient_error=error,
            initial_parameters_match_map=True,
            initial_inverse_metric_is_identity=True,
            hessian_used_for_initial_metric=False,
            initial_inverse_metric_positive_definite=True,
            jax_log_density=float(value), new_mcmc_sampling=False)
        (folder / 'validation.json').write_text(
            json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps(result, indent=2), flush=True)
        return

    H = np.asarray(saved['hessian'])
    precision = np.asarray(saved['precision'])
    inverse = np.asarray(saved['inv_metric'])
    value, gradient = jax.jit(jax.value_and_grad(model.logtarget))(
        jnp.asarray(q))
    hessian = jax.jit(jax.hessian(model.logtarget))
    expected = np.asarray(hessian(jnp.asarray(q)))
    error = float(np.max(abs(H - expected) / (1 + abs(expected))))
    gradient_error = float(np.max(abs(np.asarray(gradient)
        - np.asarray(saved['gradient'])) / (1 + abs(gradient))))
    if error >= 1e-7 or gradient_error >= 1e-7:
        raise ValueError('Stan and JAX derivatives differ at the MAP')

    eigenvalues, eigenvectors = np.linalg.eigh(-H)
    scaled = eigenvectors * np.maximum(eigenvalues, 1e-8)
    regularized = scaled @ eigenvectors.T
    np.testing.assert_allclose(precision, regularized, atol=1e-7, rtol=1e-7)
    np.linalg.cholesky(inverse)
    np.testing.assert_allclose(inverse, inverse.T, atol=1e-12)
    initial = saved['initial']
    initial_q = np.concatenate((initial['z_mu'], initial['z_logsigma'],
        np.atleast_1d(initial['zeta']), initial['log_hyper']))
    np.testing.assert_array_equal(initial_q, q)
    identity_error = float(abs(precision @ inverse - np.eye(205)).max())
    if identity_error >= 1e-6:
        raise ValueError('The initial inverse metric is numerically unstable')

    result = dict(passed=True, model_fingerprint=model.fingerprint,
        dimension=205, maximum_scaled_hessian_error=error,
        maximum_scaled_gradient_error=gradient_error,
        precision_eigenvalue_floor=1e-8,
        initial_parameters_match_map=True,
        covariance_is_inverse_precision=True,
        maximum_inverse_residual=identity_error,
        initial_inverse_metric_positive_definite=True,
        jax_log_density=float(value), new_mcmc_sampling=False)
    (folder / 'validation.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
