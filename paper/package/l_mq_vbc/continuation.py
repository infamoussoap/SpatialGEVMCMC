"""Finite C2 likelihood surrogate used only for variational optimization."""
import jax.numpy as jnp


def polynomial_exp(value, limit=40.0):
    """Continue exp quadratically above limit, matching two derivatives."""
    ordinary = jnp.exp(jnp.where(value <= limit, value, limit))
    excess = jnp.where(value > limit, value - limit, 0.0)
    continued = jnp.exp(limit) * (1 + excess + excess**2 / 2)
    return jnp.where(value <= limit, ordinary, continued)


def gev_logpdf_continued(y, mu, eta, xi, width=0.02, penalty=1.0,
                        exponential_limit=20.0):
    """Evaluate a finite smooth surrogate of the supported GEV log density.

    Parameters
    ----------
    y, mu, eta, xi : float or jax.Array
        Broadcastable observations, location, log-scale, and shape.
    width : float, optional
        Boundary width in t = 1 + xi * (y - mu) * exp(-eta).
    penalty : float, optional
        Nonnegative quartic penalty below the boundary width.
    exponential_limit : float, optional
        Exponents above this value receive a quadratic continuation. This
        also makes the Gumbel likelihood's Gaussian expectation finite.
        The default 20 avoids astronomical losses at remote quadrature
        points; exp(20) is approximately 485 million. Sensitivity to this
        surrogate setting should be checked independently of MCMC accuracy.

    Returns
    -------
    log_density : jax.Array
        Surrogate log density. For t >= width and exponents below the limit,
        this equals the exact GEV density, including its zero-shape limit.
        Below width, log(t) has its second-order Taylor continuation and a
        quartic penalty. Both joins preserve two derivatives. Polynomial
        tails replace otherwise nonintegrable exponential tails; this is a
        surrogate objective, not a reverse KL to the exact GEV posterior.
    """
    inverse_scale = polynomial_exp(-eta, exponential_limit)
    z = (y - mu) * inverse_scale
    u = xi * z
    t = 1 + u

    safe_t = jnp.where(t >= width, t, width)
    displacement = jnp.where(t < width, (t - width) / width, 0.0)
    log_t = jnp.where(t >= width, jnp.log(safe_t),
                      jnp.log(width) + displacement - displacement**2 / 2)

    small = jnp.abs(u) < 1e-5
    us = jnp.where(small, u, 0.0)
    series = 1 - us / 2 + us**2 / 3 - us**3 / 4 + us**4 / 5
    safe_xi = jnp.where(small, 1.0, xi)
    a = jnp.where(small, z * series, log_t / safe_xi)

    rate = polynomial_exp(-a, exponential_limit)
    return -eta - log_t - a - rate - penalty * displacement**4
