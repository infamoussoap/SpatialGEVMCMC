"""Gaussian return-level moments and station field projection."""
import numpy as np

from package._shared.summaries import return_coefficient


def station_fields(model, fields):
    n = model.n_vertices
    mu = (model.B @ fields[:, :n].T).T + model.intercepts[0]
    eta = (model.B @ fields[:, n:].T).T + model.intercepts[1]

    return mu, eta


def gaussian_return_mean(mu, eta, eta_variance, zeta_mean, zeta_variance,
                         eta_zeta_covariance, xi_max=.5, order=61):
    """Integrate the MQ return mean using Gaussian exponential tilting."""
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    tilted_zeta = (zeta_mean + np.asarray(eta_zeta_covariance)[..., None]
                   + np.sqrt(2 * zeta_variance) * nodes)
    coefficients = return_coefficient(xi_max * np.tanh(tilted_zeta), 100)
    expectation = coefficients @ weights / np.sqrt(np.pi)

    return mu + np.exp(eta + .5 * eta_variance) * expectation
