"""Likelihood, quadrature, and low-rank optimization regression checks."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import scipy.sparse as ss

from package.mcmc.likelihood import gev_logpdf
from package.l_mq_vbc.continuation import (gev_logpdf_continued,
                                       polynomial_exp)
from package.l_mq_vbc.variational import (QuadratureEngine,
                                      VariationalCorrection)


class ToyCentered:
    def __init__(self, gaussian=False):
        self.n = 2
        self.B = ss.eye(2, format="csr")
        if gaussian:
            values = np.array([0.7, 1.1, 0.9, 1.3])
        else:
            values = np.array([1.8, 2.2, 2.4, 3.2])

        data = SimpleNamespace(values=values,
                               station_index=np.array([0, 0, 1, 1]))
        self.source = SimpleNamespace(data=data, n_stations=2,
                                       xi_config=SimpleNamespace(xi_max=0.5))

    def precisions(self, theta):
        return [ss.eye(2, format="csr"), ss.eye(2, format="csr")], None, None

    def parameters(self, mode, theta):
        return np.column_stack((mode[:2], mode[2:], np.full(2, theta[4])))


def gaussian_loglik(y, mu, eta, xi):
    return -0.5 * (y - eta)**2 - 0.5 * jnp.log(2 * jnp.pi)


def test_continuation_agrees_with_exact_likelihood_and_zero_shape():
    y = np.array([0.5, 2., 6.])
    for xi in (-0.1, 0., 1e-12, 0.2):
        actual = gev_logpdf_continued(y, 1., 0.4, xi)
        expected = gev_logpdf(y, 1., 0.4, xi)
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_continuation_has_finite_values_and_derivatives_outside_support():
    def objective(parameters):
        return gev_logpdf_continued(2., parameters[0], parameters[1], 0.2)

    for parameters in ([20., 0.], [-20., -20.], [20., -40.], [0., 40.]):
        parameters = jnp.asarray(parameters)
        assert np.isfinite(objective(parameters))
        assert np.isfinite(jax.grad(objective)(parameters)).all()
        assert np.isfinite(jax.hessian(objective)(parameters)).all()


def test_continuation_matches_two_derivatives_at_joins():
    def support_curve(t):
        return gev_logpdf_continued((t - 1) / 0.2, 0., 0., 0.2,
                                    width=0.2)

    for function, point in ((support_curve, 0.2), (polynomial_exp, 40.0)):
        current = function
        for _ in range(3):
            center = float(current(point))
            assert_allclose(current(point - 1e-9), center, rtol=2e-7)
            assert_allclose(current(point + 1e-9), center, rtol=2e-7)
            current = jax.grad(current)


def test_lowrank_gradient_and_hessian_match_finite_differences():
    model = ToyCentered()
    covariance = np.tile(np.diag([0.03, 0.02]), (2, 1, 1))
    basis = np.array([[1., -1.], [1., 1.]])
    problem = VariationalCorrection(model, np.zeros(5), [1, 1, 0.1, 0.2],
                                     covariance, basis, quadrature_order=9)
    coefficients = np.array([0.02, -0.01, -0.015, 0.025])
    value, gradient, hessian = problem.evaluate(coefficients, hessian=True)
    step = 1e-5
    differences, columns = [], []
    for direction in np.eye(4):
        plus = problem.evaluate(coefficients + step * direction)
        minus = problem.evaluate(coefficients - step * direction)
        differences.append((plus[0] - minus[0]) / (2 * step))
        columns.append((plus[1] - minus[1]) / (2 * step))

    assert np.isfinite(value)
    assert_allclose(gradient, differences, rtol=1e-7, atol=1e-8)
    assert_allclose(hessian, np.column_stack(columns), rtol=1e-7, atol=1e-8)


def test_gaussian_conditional_mode_needs_no_variational_correction():
    model = ToyCentered(gaussian=True)
    eta_mode = np.array([0.6, 2.2 / 3])
    mode = np.r_[np.zeros(2), eta_mode]
    covariance = np.tile(np.diag([0.2, 1 / 3]), (2, 1, 1))
    basis = np.array([[1., -1.], [1., 1.]])
    engine = QuadratureEngine(model, log_likelihood=gaussian_loglik)
    problem = VariationalCorrection(model, np.zeros(5), mode, covariance,
                                     basis, engine=engine)
    result = problem.fit()

    assert result.report["converged"]
    assert_allclose(result.coefficients, 0, atol=1e-12)
    assert_allclose(result.station_shift, 0, atol=1e-12)
    assert result.report["gradient_inf"] < 1e-12


def test_constant_direction_and_single_node_fits_reproduce_each_other():
    model = ToyCentered()
    mode = np.array([1., 1., 0.1, 0.2])
    covariance = np.tile(np.diag([0.03, 0.02]), (2, 1, 1))
    global_problem = VariationalCorrection(model, np.zeros(5), mode,
                                           covariance, np.ones((2, 1)))
    spatial_problem = VariationalCorrection(model, np.zeros(5), mode,
                                            covariance, np.ones((2, 1)))
    global_fit = global_problem.fit(tolerance=1e-9)
    spatial_fit = spatial_problem.fit(initial=np.array([0.2, -.1]),
                                      tolerance=1e-9)

    assert global_problem.engine is spatial_problem.engine
    assert global_fit.report["converged"]
    assert spatial_fit.report["converged"]
    assert_allclose(global_fit.shift, spatial_fit.shift, atol=1e-6)
    assert_allclose(global_fit.station_shift,
                    global_fit.shift.reshape(2, 2).T, atol=1e-14)
    assert global_fit.report["objective_reduction"] > 0


def test_shared_engine_cache_respects_exponential_continuation():
    model = ToyCentered()
    covariance = np.tile(np.diag([0.03, 0.02]), (2, 1, 1))
    arguments = (model, np.zeros(5), np.array([1., 1., 0.1, 0.2]),
                 covariance, np.ones((2, 1)))
    ordinary = VariationalCorrection(*arguments)
    repeated = VariationalCorrection(*arguments)
    alternative = VariationalCorrection(*arguments, exponential_limit=25)

    assert ordinary.engine is repeated.engine
    assert alternative.engine is not ordinary.engine
    assert ordinary.engine.exponential_limit == 20
    assert alternative.engine.exponential_limit == 25


def test_quadrature_orders_and_continuations_are_stable_when_supported():
    model = ToyCentered()
    mode = np.array([1., 1., 0.1, 0.2])
    covariance = np.tile(np.diag([0.01, 0.01]), (2, 1, 1))
    basis = np.ones((2, 1))
    estimates = []
    for order, width, penalty in ((9, 0.02, 1.), (13, 0.02, 1.),
                                   (17, 0.02, 1.), (9, 0.01, 1.),
                                   (9, 0.02, 0.5)):
        problem = VariationalCorrection(model, np.zeros(5), mode, covariance,
                                         basis, order, width, penalty)
        result = problem.fit()
        assert result.report["converged"]
        estimates.append(result.coefficients)

    assert_allclose(estimates, np.tile(estimates[0], (5, 1)), atol=1e-8)
