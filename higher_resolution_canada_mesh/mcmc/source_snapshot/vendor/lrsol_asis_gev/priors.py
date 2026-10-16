"""Normalized, independent 2-D Matérn PC priors on range rho and field SD tau.

    P(rho < rho0) = p_rho; P(tau > tau0) = p_tau.

In log coordinates r=log(rho), t=log(tau), BOTH Jacobians are included.
Reference: Fuglstad et al. (2019), doi:10.1080/01621459.2017.1415907.
"""
import math
import jax.numpy as jnp
import numpy as np
from .config import _Immutable, positive


class PCPrior(_Immutable):
    """Independent PC priors for a 2-D Matérn field's range and SD.

    Parameters
    ----------
    rho0, tau0 : float
        Range threshold in mesh units and continuum field SD threshold.
    p_rho, p_tau : float
        Probabilities P(rho < rho0) and P(tau > tau0), strictly in (0, 1).

    References
    ----------
    Fuglstad et al., Constructing Priors that Penalize the Complexity of
    Gaussian Random Fields, JASA, 2019.
    https://doi.org/10.1080/01621459.2017.1415907
    """

    def __init__(self, rho0, p_rho, tau0, p_tau):
        self.rho0 = rho0
        self.p_rho = p_rho
        self.tau0 = tau0
        self.p_tau = p_tau

        positive("rho0 (in mesh coordinate units)", self.rho0)
        positive("tau0 (field SD)", self.tau0)
        for name in ("p_rho", "p_tau"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not 0 < value < 1):
                raise ValueError(
                    f"{name} must be a number strictly between 0 and 1")
        positive("calibrated PC range rate", self.range_rate)
        positive("calibrated PC SD rate", self.sd_rate)

        self._sealed = True

    @property
    def range_rate(self):
        return -math.log(self.p_rho) * self.rho0

    @property
    def sd_rate(self):
        return -math.log(self.p_tau) / self.tau0

    def logpdf_logs(self, log_rho, log_tau):
        """JAX density with respect to d(log rho) d(log tau)."""
        R, S = self.range_rate, self.sd_rate
        return (math.log(R) + math.log(S) - log_rho + log_tau
                - jnp.exp(math.log(R) - log_rho)
                - jnp.exp(math.log(S) + log_tau))

    def logpdf(self, rho, tau):
        """Density with respect to d rho d tau."""
        rho, tau = jnp.asarray(rho), jnp.asarray(tau)
        good = (rho > 0) & (tau > 0)
        r = jnp.log(jnp.where(good, rho, 1.0))
        t = jnp.log(jnp.where(good, tau, 1.0))
        return jnp.where(good, self.logpdf_logs(r, t) - r - t, -jnp.inf)

    def range_cdf(self, rho):
        rho = np.asarray(rho, dtype=float)
        out = np.exp(-self.range_rate / np.where(rho > 0, rho, 1.0))
        return np.where(rho > 0, out, 0.0)

    def sd_survival(self, tau):
        tau = np.asarray(tau, dtype=float)
        return np.exp(-self.sd_rate * np.maximum(tau, 0.0))

    def median_logs(self):
        return np.log(
            [self.range_rate / math.log(2),
             math.log(2) / self.sd_rate])

    def sample(self, rng, size=None):
        """Draw (rho, tau) from the prior for prior checks."""
        er = np.maximum(rng.exponential(size=size), np.finfo(float).tiny)
        et = np.maximum(rng.exponential(size=size), np.finfo(float).tiny)
        return self.range_rate / er, et / self.sd_rate
