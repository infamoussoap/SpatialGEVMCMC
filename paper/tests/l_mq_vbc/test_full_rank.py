"""Sparse full-rank identities, optimization and damping checks."""
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest
import scipy.sparse as ss
from scipy.sparse.linalg import spsolve

from package.l_mq_vbc import SparseVariationalCorrection
from .test_adaptive import GaussianModel
from package.l_mq_vbc.variational import (QuadratureEngine,
                                          VariationalCorrection)


def gaussian_loglik(y, mu, eta, xi):
    return -.5 * (y - mu - 2 * eta)**2 - .5 * jnp.log(2 * jnp.pi)


def make_problem(n=4, loglik=gaussian_loglik):
    Q = ss.diags((np.full(n - 1, -.2), np.full(n, 1.5),
                   np.full(n - 1, -.2)), (-1, 0, 1), format='csc')
    model = GaussianModel(n, np.linspace(-1., 2., n), precision=Q)
    covariance = np.tile(np.diag([.04, .09]), (n, 1, 1))
    mode = np.r_[np.zeros(n), np.linspace(.1, .3, n)]
    engine = QuadratureEngine(model, quadrature_order=3, log_likelihood=loglik)
    return SparseVariationalCorrection(model, np.zeros(5), mode, covariance,
                                         quadrature_order=3, engine=engine)


def test_sparse_objective_matches_identity_basis_exactly():
    problem = make_problem()
    covariance = np.tile(np.diag([.04, .09]), (problem.n, 1, 1))
    dense = VariationalCorrection(problem.model, problem.theta, problem.mode,
                                    covariance, np.eye(problem.n),
                                    quadrature_order=3, engine=problem.engine)
    coefficients = np.array([.1, -.2, .05, .3, -.05, .1, -.1, .02])
    value, gradient, H = problem.evaluate(coefficients, hessian=True)
    expected = dense.evaluate(coefficients, hessian=True)

    assert ss.isspmatrix_csc(H)
    assert_allclose(value, expected[0], atol=1e-12)
    assert_allclose(gradient, expected[1], atol=1e-12)
    assert_allclose(H.toarray(), expected[2], atol=1e-12)


def test_sparse_derivatives_match_finite_differences():
    problem = make_problem()
    coefficients = np.array([.1, -.2, .05, .3, -.05, .1, -.1, .02])
    _, gradient, H = problem.evaluate(coefficients, hessian=True)
    finite_gradient, columns = [], []
    epsilon = 1e-5
    for direction in np.eye(problem.rank):
        plus = problem.evaluate(coefficients + epsilon * direction)
        minus = problem.evaluate(coefficients - epsilon * direction)
        finite_gradient.append((plus[0] - minus[0]) / (2 * epsilon))
        columns.append((plus[1] - minus[1]) / (2 * epsilon))

    assert_allclose(gradient, finite_gradient, atol=1e-9)
    assert_allclose(H.toarray(), np.column_stack(columns), atol=1e-9)


def test_sparse_gaussian_fit_matches_analytic_solution_without_densifying(
        monkeypatch):
    problem = make_problem(n=16)
    y = problem.model.source.data.values
    Q = problem.prior_precision
    X = ss.hstack((ss.eye(problem.n), 2 * ss.eye(problem.n)), format='csr')
    expected_mean = spsolve(Q + X.T @ X, X.T @ y)
    expected_shift = expected_mean - problem.mode

    def forbid_dense(*args, **kwargs):
        raise AssertionError('Sparse full-rank fit formed a dense matrix')

    monkeypatch.setattr(ss.csc_matrix, 'toarray', forbid_dense)
    monkeypatch.setattr(ss.csr_matrix, 'toarray', forbid_dense)
    result = problem.fit(tolerance=1e-10)

    assert result.report['converged']
    assert result.report['final_hessian_minimum_pivot'] > 0
    assert not result.report['dense_mesh_hessian_formed']
    assert not result.report['covariance_updated']
    assert result.report['hessian_nnz'] < 4 * problem.rank
    assert_allclose(result.shift, expected_shift, atol=1e-12)
    assert_allclose(result.station_shift,
                    expected_shift.reshape(2, problem.n).T, atol=1e-12)
    assert_allclose(result.coefficients, result.shift, atol=1e-12)


def test_full_rank_objective_improves_on_a_restricted_spatial_fit():
    problem = make_problem()
    covariance = np.tile(np.diag([.04, .09]), (problem.n, 1, 1))
    restricted = VariationalCorrection(
        problem.model, problem.theta, problem.mode, covariance,
        np.ones((problem.n, 1)), quadrature_order=3, engine=problem.engine)
    lowrank = restricted.fit()
    result = problem.fit(initial=lowrank.shift, tolerance=1e-10)

    assert_allclose(result.report['initial_objective'],
                    lowrank.report['final_objective'], atol=1e-12)
    assert result.report['final_objective'] < lowrank.report['final_objective']
    assert result.report['converged']


def test_sparse_damping_is_temporary_and_final_hessian_is_checked():
    def quartic_loglik(y, mu, eta, xi):
        return -.25 * eta**4 + .5 * eta**2 + y * eta

    model = GaussianModel(1, [.4], precision=[[.1]])
    covariance = np.array([np.diag([.001, .001])])
    engine = QuadratureEngine(model, quadrature_order=3,
                               log_likelihood=quartic_loglik)
    problem = SparseVariationalCorrection(
        model, np.zeros(5), np.zeros(2), covariance, quadrature_order=3,
        engine=engine)
    initial_hessian = problem.evaluate(np.zeros(2), hessian=True)[2]
    result = problem.fit(tolerance=1e-9)

    assert initial_hessian[1, 1] < 0
    assert result.report['temporary_damping_steps'] > 0
    assert result.report['converged']
    assert result.report['final_hessian_minimum_pivot'] > 0
    assert result.report['gradient_inf'] < 1e-9


def test_shared_engine_is_reused_and_initial_inputs_are_checked():
    problem = make_problem()
    covariance = np.tile(np.diag([.04, .09]), (problem.n, 1, 1))
    ordinary = SparseVariationalCorrection(
        problem.model, problem.theta, problem.mode, covariance)
    lowrank = VariationalCorrection(
        problem.model, problem.theta, problem.mode, covariance,
        np.ones((problem.n, 1)))

    assert ordinary.engine is lowrank.engine
    with pytest.raises(ValueError, match='nodal vector'):
        problem.fit(initial=np.zeros(problem.rank - 1))
    with pytest.raises(ValueError, match='positive'):
        problem.fit(maxiter=0)
    with pytest.raises(ValueError, match='different model'):
        SparseVariationalCorrection(
            problem.model, problem.theta, problem.mode, covariance,
            quadrature_order=9, engine=problem.engine)
