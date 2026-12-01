"""Independent Gaussian identities and GEV derivative checks for joint VBC."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import scipy.sparse as ss

from vbc_comparison.joint_vbc import (JointQuadratureEngine,
                                      JointVariationalCorrection)


class ToyCentered:
    """Two field nodes and three stations with off-node interpolation."""

    def __init__(self, values):
        self.n = 2
        self.B = ss.csr_matrix([[1., 0.], [.3, .7], [0., 1.]])
        self.offsets = np.array([.4, -.2])
        data = SimpleNamespace(values=np.asarray(values),
                               station_index=np.array([0, 0, 1, 1, 2, 2]))
        self.source = SimpleNamespace(
            data=data, n_stations=3,
            xi_config=SimpleNamespace(xi_max=.5))
        self.Q = [ss.csc_matrix([[1.5, -.2], [-.2, 1.3]]),
                  ss.csc_matrix([[1.1, -.1], [-.1, 1.7]])]

    def precisions(self, theta):
        return self.Q, None, None

    def parameters(self, mode, theta):
        fields = mode.reshape(2, self.n)
        means = (self.B @ fields.T) + self.offsets
        return np.column_stack((means, np.full(3, theta[4])))


def gaussian_loglik(y, mu, eta, xi):
    return -.5 * (y - mu - 2 * eta)**2 - .5 * jnp.log(2 * jnp.pi)


def test_joint_gaussian_fit_matches_independent_analytic_mean():
    model = ToyCentered([.7, 1.1, .9, 1.3, -.3, .1])
    mode = np.array([.1, -.2, .05, .1])
    covariance = np.tile([[.05, .012], [.012, .03]], (3, 1, 1))
    engine = JointQuadratureEngine(model, quadrature_order=5,
                                   log_likelihood=gaussian_loglik)
    problem = JointVariationalCorrection(
        model, np.zeros(5), mode, covariance, quadrature_order=5,
        engine=engine)

    observation_A = model.B.toarray()[model.source.data.station_index]
    X = np.column_stack((observation_A, 2 * observation_A))
    offset = model.offsets @ np.array([1., 2.])
    Q = ss.block_diag(model.Q).toarray()
    expected_H = Q + X.T @ X
    expected_mean = np.linalg.solve(
        expected_H, X.T @ (model.source.data.values - offset))
    _, _, actual_H = problem.evaluate(np.zeros(4), hessian=True)
    result = problem.fit(tolerance=1e-10, progress=False)

    assert result.report['converged']
    assert result.report['final_hessian_minimum_pivot'] > 0
    assert result.report['gradient_inf'] < 1e-10
    assert not result.report['covariance_updated']
    assert not result.report['mcmc_used_for_fitting']
    assert_allclose(actual_H.toarray(), expected_H, atol=1e-12)
    assert_allclose(mode + result.field_shift, expected_mean, atol=1e-12)
    expected_station = model.B @ (expected_mean - mode).reshape(2, 2).T
    assert_allclose(result.station_shift, expected_station, atol=1e-12)


def test_joint_gev_derivatives_match_finite_differences():
    model = ToyCentered([1.8, 2.2, 2.4, 3.2, 2.1, 2.7])
    theta = np.array([0., 0., 0., 0., .1])
    mode = np.array([1., 1.2, .3, .2])
    covariance = np.tile([[.02, .003], [.003, .015]], (3, 1, 1))
    problem = JointVariationalCorrection(model, theta, mode, covariance,
                                          quadrature_order=7)
    coefficients = np.array([.01, .02, -.01, .03])
    _, gradient, H = problem.evaluate(coefficients, hessian=True)
    epsilon = 1e-5
    finite_gradient, columns = [], []

    for direction in np.eye(4):
        plus = problem.evaluate(coefficients + epsilon * direction)
        minus = problem.evaluate(coefficients - epsilon * direction)
        finite_gradient.append((plus[0] - minus[0]) / (2 * epsilon))
        columns.append((plus[1] - minus[1]) / (2 * epsilon))

    assert_allclose(gradient, finite_gradient, rtol=1e-7, atol=2e-7)
    assert_allclose(H.toarray(), np.column_stack(columns),
                    rtol=1e-7, atol=2e-7)
