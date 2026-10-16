"""Full-refresh Laplace-reference LR-SOL transitions.

Symmetric residual kicks and exact Gaussian rotations, with exact-target MH.
Each block receives its own exact-target Metropolis correction.
"""
import jax
import jax.numpy as jnp


def symmetric_flow(w, p, total_angle, center, factor, gradient, steps):
    """Reversible, volume-preserving map in reference-whitened coordinates.

    factor = L^-T, q=center+factor@w. Merged kicks cost steps+1 gradients.
    Momentum reversal makes this deterministic map an involution.
    """
    angle = total_angle / steps
    c, s = jnp.cos(angle), jnp.sin(angle)

    def residual_force(x):
        return factor.T @ gradient(center + factor @ x) + x

    p = p + 0.5 * angle * residual_force(w)

    def body(i, state):
        x, v = state
        xn, vn = c * x + s * v, c * v - s * x
        kick = jnp.where(i == steps - 1, 0.5 * angle, angle)
        return xn, vn + kick * residual_force(xn)

    return jax.lax.fori_loop(0, steps, body, (w, p))


def make_transition(logtarget, gradient, config):
    """Return a pure JAX transition with explicit PRNG and frozen reference."""

    def one(q, lp, key, nominal_angle, center, L, F):
        next_key, kp, ku, ka = jax.random.split(key, 4)
        p = jax.random.normal(kp, q.shape, dtype=q.dtype)
        jitter = (1 + config.angle_jitter
                  * (2 * jax.random.uniform(ka, dtype=q.dtype) - 1))
        angle = nominal_angle * jitter
        w = L.T @ (q - center)
        wn, pn = symmetric_flow(w, p, angle, center, F, gradient, config.steps)
        proposal = center + F @ wn
        # NEVER the continuation or Gaussian reference.
        lp1 = logtarget(proposal)
        log_ratio = lp1 - lp - 0.5 * (jnp.sum(pn * pn) - jnp.sum(p * p))
        finite = jnp.all(jnp.isfinite(proposal)) & jnp.all(
            jnp.isfinite(pn)) & jnp.isfinite(lp1)
        log_alpha = jnp.where(finite & ~jnp.isnan(log_ratio),
                              jnp.minimum(0.0, log_ratio), -jnp.inf)
        accept = jnp.log(jax.random.uniform(ku, dtype=q.dtype)) < log_alpha
        newq = jnp.where(accept, proposal, q)
        newlp = jnp.where(accept, lp1, lp)
        return (newq, newlp, next_key), (accept, jnp.exp(log_alpha), log_ratio,
                                         ~finite)

    return one


def initialize_dual_averaging(angles):
    """Columns: iteration, hbar, averaged log angle, log(10*initial angle)."""
    return jnp.stack((jnp.zeros_like(angles), jnp.zeros_like(angles),
                      jnp.log(angles), jnp.log(10 * angles)), axis=-1)


def dual_averaging_step(state, alpha, config):
    t = state[..., 0] + 1
    weight = 1 / (t + 10)
    hbar = (1 - weight) * state[...,
                                1] + weight * (config.target_accept - alpha)
    log_angle = state[..., 3] - jnp.sqrt(t) / 0.05 * hbar
    log_angle = jnp.clip(log_angle, jnp.log(config.min_total_angle),
                         jnp.log(config.max_total_angle))
    average_weight = t**(-0.75)
    average = average_weight * log_angle + (1 - average_weight) * state[..., 2]
    new = jnp.stack((t, hbar, average, state[..., 3]), axis=-1)
    return new, jnp.exp(log_angle)
