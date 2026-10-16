"""GEV exact-support log density plus deterministic force-only continuation."""
import jax.numpy as jnp
import numpy as np


def _log1p_ratio(u):
    small = jnp.abs(u) < 1e-5
    # The inactive quotient must also be finite for automatic differentiation.
    raw = jnp.log1p(u) / jnp.where(small, 1.0, u)
    us = jnp.where(small, u, 0.0)
    series = 1 - us / 2 + us * us / 3 - us**3 / 4 + us**4 / 5
    return jnp.where(small, series, raw)


def gev_logpdf(y, mu, logsigma, xi):
    """Log density including the continuous xi=0 limit and exact GEV support.

    No positive-data restriction is imposed. A zero is valid if it is inside
    support. Log densities below floating-point range return -inf, never NaN.
    """
    z = (y - mu) * jnp.exp(-logsigma)
    u = xi * z
    valid = (1 + u > 0) & jnp.isfinite(u) & jnp.isfinite(z)
    safe = jnp.where(valid, u, 0.0)
    a = jnp.where(valid, z, 0.0) * _log1p_ratio(safe)
    lp = -logsigma - jnp.log1p(safe) - a - jnp.exp(-a)
    return jnp.where(valid & jnp.isfinite(lp), lp, -jnp.inf)


def gev_logpdf_extended(y, mu, logsigma, xi):
    """Force-only continuation. NEVER used as a Metropolis acceptance target.

    Away from the boundary (1+xi*z >= 1e-9) and exponential overflow, it equals
    gev_logpdf. Near/outside the boundary the log argument is clamped; outside
    support a quadratic penalty is added.
    The integrator still executes all prescribed steps; it does not stop early
    on a boundary crossing. Nonfinite complete proposals are rejected.
    """
    z = (y - mu) * jnp.exp(-logsigma)
    u = xi * z
    small = jnp.abs(u) < 1e-5
    clipped_u = jnp.maximum(u, -1 + 1e-9)
    raw = jnp.log1p(clipped_u) / jnp.where(small, 1.0, u)
    us = jnp.where(small, u, 0.0)
    series = 1 - us / 2 + us * us / 3 - us**3 / 4 + us**4 / 5
    a = z * jnp.where(small, series, raw)
    return (-logsigma - jnp.log1p(clipped_u) - a
            - jnp.exp(jnp.minimum(-a, 700.0))
            - 1e4 * jnp.minimum(1 + u, 0.0)**2)


def gev_scores_extended(y, mu, logsigma, xi):
    """Explicit scores of the force continuation, including xi=0.

    Parameters
    ----------
    y, mu, logsigma, xi : jax.Array or float
        Observations and GEV parameters with broadcastable shapes.

    Returns
    -------
    scores : tuple of jax.Array
        Derivatives with respect to mu, log sigma, and xi.
    """
    inverse_scale = jnp.exp(-logsigma)
    z = (y - mu) * inverse_scale
    u = xi * z
    small = jnp.abs(u) < 1e-5
    floor = -1 + 1e-9
    clipped = jnp.maximum(u, floor)
    clip_derivative = jnp.where(u > floor, 1.0,
                                jnp.where(u < floor, 0.0, 0.5))
    log_t = jnp.log1p(clipped)
    safe_u = jnp.where(small, 1.0, u)
    us = jnp.where(small, u, 0.0)
    series = 1 - us / 2 + us**2 / 3 - us**3 / 4 + us**4 / 5
    series_derivative = -0.5 + 2 * us / 3 - 3 * us**2 / 4 + 4 * us**3 / 5
    a = z * jnp.where(small, series, log_t / safe_u)

    cap_derivative = jnp.where(-a < 700.0, 1.0,
                               jnp.where(-a > 700.0, 0.0, 0.5))
    a_score = jnp.exp(jnp.minimum(-a, 700.0)) * cap_derivative - 1
    u_score = (-clip_derivative / (1 + clipped)
               - 2e4 * jnp.minimum(1 + u, 0.0))
    # Off the series branch a=log(1+clipped_u)/xi. Differentiate this
    # identity directly: the z derivative is exactly zero below the clamp.
    # Cancelling two exponentially large terms would lose this finite force.
    a_z = jnp.where(small, series + us * series_derivative,
                    clip_derivative / (1 + clipped))
    safe_xi = jnp.where(small, 1.0, xi)
    a_xi = jnp.where(small, z**2 * series_derivative,
                     (u * clip_derivative / (1 + clipped) - log_t)
                     / safe_xi**2)
    z_score = a_score * a_z + u_score * xi
    xi_score = a_score * a_xi + u_score * z
    return -inverse_scale * z_score, -1 - z * z_score, xi_score


def local_loglik(params, y, xi_max):
    """A single observed block, parameters (mu, log sigma, zeta)."""
    return gev_logpdf_extended(y, params[0], params[1],
                               xi_max * jnp.tanh(params[2]))


def return_level(mu, logsigma, xi, period):
    """GEV 1-1/T quantile; period T is in the units of the supplied blocks.

    This is a NumPy postprocessing function, supporting broadcasting.

    Parameters
    ----------
    mu, logsigma, xi : float or np.ndarray
        Location, natural log-scale, and shape with broadcastable shapes.
    period : float or np.ndarray
        Return period greater than one, in units of the observed blocks.

    Returns
    -------
    level : np.ndarray or np.float64
        Return level at the broadcast shape of the inputs.
    """
    T = np.asarray(period, dtype=float)
    if not np.isfinite(T).all() or np.any(T <= 1):
        raise ValueError("Return periods must be finite and greater than one")
    g = -np.log(-np.log1p(-1 / T))
    v = np.asarray(xi) * g
    small = np.abs(v) < 1e-6
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = np.expm1(v) / np.where(small, 1.0, v)
        ratio = np.where(small, 1 + v / 2 + v * v / 6 + v**3 / 24 + v**4 / 120,
                         ratio)
        return np.asarray(mu) + np.exp(logsigma) * g * ratio
