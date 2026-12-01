"""Third-order conditional Laplace mean correction for the GEV fields."""
import time

import jax
import jax.numpy as jnp
import numpy as np

from package.mcmc.likelihood import gev_logpdf


def contract_third_shift(interpolation, covariance, third, factor):
    """Contract local negative-log-density derivatives and solve sparsely.

    Parameters
    ----------
    interpolation : (n, m) scipy.sparse matrix
        Station interpolation in fixed station order.
    covariance : (n, 2, 2) np.ndarray
        Conditional station covariance projected from the Laplace Hessian.
    third : (n, 2, 2, 2) np.ndarray
        Third predictor derivatives of negative log likelihood at the mode,
        summed over the observations belonging to each station.
    factor : package.l_mq.sparse.SparseFactor
        Positive conditional field precision factor.

    Returns
    -------
    field_shift : (2 * m,) np.ndarray
        Leading Laplace mean shift, -H^{-1}(Phi''' : H^{-1}) / 2.
    """
    n = interpolation.shape[0]
    covariance = np.asarray(covariance, dtype=float)
    third = np.asarray(third, dtype=float)
    if covariance.shape != (n, 2, 2) or third.shape != (n, 2, 2, 2):
        raise ValueError('Station covariance and third derivatives differ')
    if not np.isfinite(covariance).all() or not np.isfinite(third).all():
        raise ValueError('Finite covariance and derivatives are required')

    contraction = np.einsum('nabc,nbc->na', third, covariance)
    projected = np.concatenate([interpolation.T @ contraction[:, field]
                                for field in range(2)])
    return -.5 * np.asarray(factor.solve(projected))


def compute_taylor_shift(centered_model, theta, mode, covariance, factor):
    """Compute a local third-order mean correction without continuation.

    This is the leading conditional Laplace moment correction, using the
    supported GEV likelihood at the conditional mode. It is a coherent
    Gaussian mean-shift baseline, not the complete INLA marginal
    simplified-Laplace reconstruction. All covariance and hyperparameter
    terms remain fixed.

    Parameters
    ----------
    centered_model : package.l_mq.model.CenteredGEV
        Spatial model with sparse station interpolation.
    theta : (5,) np.ndarray
        Frozen modal hyperparameters.
    mode : (2 * m,) np.ndarray
        Frozen conditional field mode.
    covariance : (n, 2, 2) np.ndarray
        Conditional station covariance blocks.
    factor : package.l_mq.sparse.SparseFactor
        Original conditional precision factor.

    Returns
    -------
    result : dict
        Field and station shifts, local contractions and timed diagnostics.
    """
    started = time.perf_counter()
    model = centered_model
    parameters = model.parameters(mode, theta)[:, :2]
    observations = np.asarray(model.source.data.station_index)
    values = np.asarray(model.source.data.values)
    xi = float(model.source.xi_config.xi_max * np.tanh(theta[4]))
    support = 1 + xi * (values - parameters[observations, 0]) * np.exp(
        -parameters[observations, 1])
    if np.min(support) <= 0:
        raise ValueError('The Laplace mode must lie inside exact GEV support')

    def nll(p, y):
        return -gev_logpdf(y, p[0], p[1], xi)

    third_derivative = jax.jacfwd(jax.hessian(nll))

    @jax.jit
    def evaluate(p, y):
        local = jax.vmap(third_derivative)(p[observations], y)
        return jax.ops.segment_sum(local, observations, len(parameters))

    third = np.asarray(evaluate(jnp.asarray(parameters), jnp.asarray(values)))
    derivative_s = time.perf_counter() - started
    shift = contract_third_shift(model.B, covariance, third, factor)
    n = model.n
    station_shift = np.column_stack((model.B @ shift[:n],
                                     model.B @ shift[n:]))
    if not np.isfinite(shift).all():
        raise FloatingPointError('Nonfinite third-order field mean shift')

    report = dict(method='third_order_laplace_mean',
                  exact_supported_likelihood=True, continuation_used=False,
                  minimum_mode_support=float(np.min(support)),
                  derivative_s=derivative_s,
                  fit_s=time.perf_counter() - started,
                  covariance_updated=False, hyperparameters_updated=False,
                  interpretation='Leading local Laplace moment expansion; '
                  'not a full INLA marginal simplified-Laplace fit')
    return dict(field_shift=shift, station_shift=station_shift,
                station_third=third, report=report)
