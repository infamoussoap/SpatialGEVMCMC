"""Exact GEV support probabilities under Gaussian station predictors."""
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr


def gaussian_support_probabilities(mu, eta, covariance, xi, minimum_y,
                                   maximum_y, order=41):
    """Integrate station support failures over conditional Gaussian location.

    Parameters
    ----------
    mu, eta : (N,) np.ndarray
        Gaussian station means of location and log-scale.
    covariance : (N, 2, 2) np.ndarray
        Covariance of the two predictors at each station.
    xi : float
        Fixed common GEV shape at the hyperparameter node.
    minimum_y, maximum_y : (N,) np.ndarray
        Smallest and largest observed block maximum at each station.
    order : int
        Number of Gauss-Hermite nodes for the log-scale integral.

    Returns
    -------
    probabilities : (N,) np.ndarray
        Numerically integrated probabilities of violating any observation
        at each station. Their sum estimates a union bound for a joint draw.
        The integration error is not a rigorous bound; check order stability.
    """
    mu, eta, minimum_y, maximum_y = np.broadcast_arrays(
        np.asarray(mu, dtype=float), np.asarray(eta, dtype=float),
        np.asarray(minimum_y, dtype=float), np.asarray(maximum_y, dtype=float))
    covariance = np.asarray(covariance, dtype=float)
    if mu.ndim != 1 or covariance.shape != (len(mu), 2, 2):
        raise ValueError('Expected station vectors and (N, 2, 2) covariance')
    if not np.isfinite(xi) or not np.isfinite(covariance).all():
        raise ValueError('Shape and covariance must be finite')
    if not np.isfinite([mu, eta, minimum_y, maximum_y]).all():
        raise ValueError('Station means and observed extrema must be finite')
    if order < 2 or int(order) != order:
        raise ValueError('Quadrature order must be an integer of at least 2')
    if not np.allclose(covariance, covariance.swapaxes(1, 2),
                       rtol=1e-10, atol=1e-12):
        raise ValueError('Predictor covariance must be symmetric')

    if np.any(np.linalg.eigvalsh(covariance) < -1e-12):
        raise ValueError('Predictor covariance must be positive semidefinite')
    if xi == 0:
        return np.zeros_like(mu)

    var_eta = np.maximum(covariance[:, 1, 1], 0)
    slope = np.divide(covariance[:, 0, 1], var_eta,
                      out=np.zeros_like(mu), where=var_eta > 0)
    var_mu = np.maximum(covariance[:, 0, 0]
                        - slope * covariance[:, 0, 1], 0)
    nodes, weights = hermgauss(int(order))
    delta = np.sqrt(2 * var_eta[:, None]) * nodes
    conditional_mu = mu[:, None] + slope[:, None] * delta
    extreme = minimum_y if xi > 0 else maximum_y

    with np.errstate(over='ignore'):
        bound = extreme[:, None] + np.exp(eta[:, None] + delta) / xi

    direction = conditional_mu - bound if xi > 0 else bound - conditional_mu
    standard_deviation = np.sqrt(var_mu[:, None])
    z = np.divide(direction, standard_deviation,
                  out=np.zeros_like(direction), where=standard_deviation > 0)
    probabilities = np.where(standard_deviation > 0, ndtr(z), direction >= 0)
    return np.clip(probabilities @ (weights / np.sqrt(np.pi)), 0, 1)
