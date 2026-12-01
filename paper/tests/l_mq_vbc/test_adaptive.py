"""Gaussian identities and approximation-only adaptive stopping checks."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest
import scipy.sparse as ss

from package.l_mq_vbc import (AdaptiveRankVBC, DEFAULT_TOLERANCES,
                            metrics_pass, omitted_diagnostics)
from package.l_mq_vbc.variational import (QuadratureEngine,
                                          VariationalCorrection)


class GaussianModel:
    def __init__(self, n, values=None, precision=None):
        self.n = n
        self.B = ss.eye(n, format='csr')
        self.precision = (ss.eye(n, format='csr') if precision is None
                          else ss.csr_matrix(precision))
        values = np.zeros(n) if values is None else np.asarray(values)
        data = SimpleNamespace(values=values, station_index=np.arange(n))
        self.source = SimpleNamespace(data=data, n_stations=n,
                                       xi_config=SimpleNamespace(xi_max=.5))

    def precisions(self, theta):
        return [self.precision, self.precision], None, None

    def parameters(self, mode, theta):
        return np.column_stack((mode[:self.n], mode[self.n:],
                                 np.full(self.n, theta[4])))


class IdentityBasis:
    def __init__(self, n):
        self.values = np.eye(n)

    def matrix(self, rank):
        return self.values[:, :rank]


class ToySummaries:
    def __init__(self, actual_passes=None):
        self.actual_passes = actual_passes
        self.actual_calls = 0

    def compare(self, old_shift, new_shift, predicted=False):
        value = float(np.sqrt(np.mean((new_shift - old_shift)**2)))
        if not predicted and self.actual_passes is not None:
            value = 0 if self.actual_passes[self.actual_calls] else 1
            self.actual_calls += 1

        return dict.fromkeys(DEFAULT_TOLERANCES, value) | {'reliable': True}


def gaussian_loglik(y, mu, eta, xi):
    return -.5 * (eta - y)**2 - .5 * jnp.log(2 * jnp.pi)


def make_adapter(max_rank=8, actual_passes=None, numerical=True):
    model = GaussianModel(max_rank)
    fit = SimpleNamespace(field_mean=np.zeros(2 * max_rank),
                           theta_mean=np.zeros(5))
    laplace = SimpleNamespace(model=model, result=fit)
    covariance = np.tile(np.diag([.04, .09]), (max_rank, 1, 1))
    engine = QuadratureEngine(model, quadrature_order=3,
                               log_likelihood=gaussian_loglik)
    check = (None if numerical is None else
             lambda adapter, result, rank: dict(passed=numerical,
                                                 status='test_check'))
    return AdaptiveRankVBC(
        laplace, ToySummaries(actual_passes), initial_rank=1,
        max_rank=max_rank, covariance=covariance,
        basis=IdentityBasis(max_rank), numerical_check=check,
        quadrature_order=3, engine=engine)


def test_omitted_gradient_and_diagonal_match_gaussian_objective():
    Q = np.array([[2., .4, .1], [.4, 1.5, .3], [.1, .3, 1.]])
    model = GaussianModel(3, [1., -.5, 1.3], precision=Q)
    covariance = np.tile(np.diag([.04, .09]), (3, 1, 1))
    mode = np.r_[[.15, -.1, .2], [.2, -.3, .1]]
    dictionary = np.array([[1., 1., 0.], [1., -.5, 1.], [1., .2, -.4]])
    engine = QuadratureEngine(model, quadrature_order=3,
                               log_likelihood=gaussian_loglik)
    current = VariationalCorrection(model, np.zeros(5), mode, covariance,
                                     dictionary[:, :1], quadrature_order=3,
                                     engine=engine)
    result = current.fit()
    diagnostics = omitted_diagnostics(current, result, dictionary[:, 1:])

    enlarged = VariationalCorrection(model, np.zeros(5), mode, covariance,
                                      dictionary, quadrature_order=3,
                                      engine=engine)
    embedded = AdaptiveRankVBC._embed_coefficients(result.coefficients, 1, 3)
    _, gradient, H = enlarged.evaluate(embedded, hessian=True)
    omitted = [1, 2, 4, 5]
    assert_allclose(diagnostics['gradient'], gradient[omitted], atol=1e-12)
    assert_allclose(diagnostics['diagonal_hessian'], np.diag(H)[omitted],
                    atol=1e-12)
    assert_allclose(diagnostics['coefficient_step'],
                    -gradient[omitted] / np.diag(H)[omitted], atol=1e-12)
    assert not diagnostics['full_omitted_hessian_formed']
    assert diagnostics['prediction_reliable']


def test_diagonal_prediction_retains_ignored_direction_interactions():
    adapter = make_adapter(max_rank=4)
    adapter.laplace.model.source.data.values[:] = [0., 1., -2., 1.5]
    adapter.objective_options['engine'] = QuadratureEngine(
        adapter.laplace.model, quadrature_order=3,
        log_likelihood=gaussian_loglik)
    adapter.basis.values = np.array([[1., 1., 0., 0.],
                                     [1., 1., 1., 0.],
                                     [1., 0., 1., 1.],
                                     [1., 0., 0., 1.]])
    adapter.prepare()
    result = adapter._fit_rank(1, np.zeros(2))
    problem = adapter.make_problem(4)
    diagnostics = omitted_diagnostics(adapter.problems[1], result,
                                      adapter.basis.matrix(4)[:, 1:])
    initial = adapter._embed_coefficients(result.coefficients, 1, 4)
    _, gradient, H = problem.evaluate(initial, hessian=True)
    omitted = [1, 2, 3, 5, 6, 7]
    g, curvature = gradient[omitted], H[np.ix_(omitted, omitted)]
    diagonal_gain = .5 * np.sum(g**2 / np.diag(curvature))
    joint_gain = .5 * g @ np.linalg.solve(curvature, g)

    assert_allclose(diagnostics['predicted_objective_gain'], diagonal_gain)
    assert not np.isclose(diagonal_gain, joint_gain)


def test_invalid_curvature_is_flagged_without_positive_newton_score():
    local_hessian = np.array([[[-2., 0.], [0., 1.]],
                              [[1., 0.], [0., 1.]]])
    engine = SimpleNamespace(evaluate=lambda *args: (0., np.ones((2, 2)),
                                                     local_hessian))
    model = GaussianModel(2, precision=np.eye(2) * .5)
    problem = SimpleNamespace(model=model, engine=engine, mode=np.zeros(4),
                               mu_nodes=np.zeros((2, 1)),
                               eta_nodes=np.zeros((2, 1)), xi=0.)
    result = SimpleNamespace(shift=np.zeros(4), station_shift=np.zeros((2, 2)))
    diagnostics = omitted_diagnostics(problem, result, np.eye(2),
        precision=ss.block_diag([model.precision, model.precision]))

    assert diagnostics['invalid_curvature_count'] == 1
    assert not diagnostics['prediction_reliable']
    assert_allclose(diagnostics['coefficient_step'],
                    [0., -2 / 3, -2 / 3, -2 / 3])
    assert_allclose(diagnostics['predicted_objective_gain'], 1.)


def test_two_successive_verified_doublings_precede_selection():
    adapter = make_adapter()
    callbacks = []
    result = adapter.run(progress=False, callback=lambda a, r, f, row:
                          callbacks.append((r, row is None)))

    assert result.fitted_ranks == [1, 2, 4]
    assert result.selected_rank == 4
    assert result.candidate_rank == 4
    assert result.rank_converged and result.numerically_reliable
    assert result.status == 'converged'
    assert callbacks == [(1, True), (2, False), (4, False)]
    assert [row['consecutive_passes'] for row in result.history] == [1, 2]
    assert_allclose(result.last_fit.coefficients, 0, atol=1e-12)
    assert result.timing['total_selection_s'] > 0
    assert result.timing['verified_summary_s'] >= 0
    for row in result.history:
        assert row['expansion_reason'] == 'verified_stopping_check'
        assert row['warm_start_objective_error'] < 1e-12


def test_failed_verified_doubling_resets_the_pass_counter():
    adapter = make_adapter(max_rank=16, actual_passes=[True, False, True,
                                                      True])
    result = adapter.run(progress=False)

    assert result.selected_rank == 16
    assert [row['consecutive_passes'] for row in result.history] == [1, 0, 1,
                                                                    2]


def test_numerical_failure_keeps_rank_and_reliability_outcomes_separate():
    adapter = make_adapter(numerical=False)
    result = adapter.run(progress=False)

    assert result.fitted_ranks == [1, 2, 4, 8]
    assert result.candidate_rank == 4
    assert result.selected_rank is None
    assert result.rank_converged and not result.numerically_reliable
    assert result.status == 'numerically_sensitive'
    assert [report['rank'] for report in result.numerical_reports] == [4, 8]


def test_missing_numerical_check_cannot_certify_a_selected_rank():
    result = make_adapter(numerical=None).run(progress=False)

    assert result.selected_rank is None
    assert result.candidate_rank == 4
    assert result.status == 'numerical_not_checked'


def test_maximum_rank_is_not_silently_accepted():
    result = make_adapter(max_rank=2).run(progress=False)

    assert result.selected_rank is None
    assert result.candidate_rank is None
    assert not result.rank_converged
    assert result.numerically_reliable
    assert result.status == 'max_rank_reached'


def test_unreliable_predictions_still_receive_verified_enlargements():
    adapter = make_adapter(max_rank=4)
    original = adapter.summaries.compare

    def compare(old_shift, new_shift, predicted=False):
        if predicted:
            return dict.fromkeys(DEFAULT_TOLERANCES) | {'reliable': False}

        return original(old_shift, new_shift)

    adapter.summaries.compare = compare
    result = adapter.run(progress=False)

    assert result.selected_rank == 4
    assert all(not row['prediction_trusted'] for row in result.history)
    assert all(row['expansion_reason'] == 'predicted_refinement'
               for row in result.history)


def test_non_nested_basis_is_rejected():
    adapter = make_adapter(max_rank=4)

    def matrix(rank):
        values = np.eye(4)[:, :rank]
        values[:, 0] *= rank
        return values

    adapter.basis.matrix = matrix
    with pytest.raises(ValueError, match='exactly nested'):
        adapter.run(progress=False)


def test_independent_holdout_certifies_the_candidate_rank():
    result = make_adapter().run(progress=False, verify_holdout=True)

    assert result.selected_rank == 4
    assert result.fitted_ranks == [1, 2, 4, 8]
    assert result.holdout_reports[0]['passed']


def test_failed_holdout_resumes_without_refitting_the_holdout():
    adapter = make_adapter(max_rank=32,
                           actual_passes=[True, True, False, True, True])
    result = adapter.run(progress=False, verify_holdout=True)

    assert result.fitted_ranks == [1, 2, 4, 8, 16, 32]
    assert not result.holdout_reports[0]['passed']
    assert result.selected_rank is None
    assert result.candidate_rank == 4
    assert result.rank_converged
    assert result.status == 'holdout_unavailable'


def test_unavailable_holdout_does_not_certify_the_maximum_rank():
    result = make_adapter(max_rank=4).run(progress=False, verify_holdout=True)

    assert result.selected_rank is None
    assert result.candidate_rank == 4
    assert result.rank_converged and result.numerically_reliable
    assert result.status == 'holdout_unavailable'


def test_failed_holdout_at_cap_checks_the_final_fit_numerically():
    adapter = make_adapter(actual_passes=[True, True, False])
    adapter.numerical_check = lambda a, result, rank: dict(
        passed=rank == 4, status='stable' if rank == 4 else 'sensitive')
    result = adapter.run(progress=False, verify_holdout=True)

    assert result.last_rank == 8
    assert result.candidate_rank == 4
    assert result.selected_rank is None
    assert not result.rank_converged
    assert not result.numerically_reliable
    assert result.status == 'max_rank_reached'
    assert [report['rank'] for report in result.numerical_reports] == [4, 8]
    assert result.numerical_reports[-1]['status'] == 'sensitive'


def test_tolerance_check_requires_every_finite_reliable_metric():
    values = dict.fromkeys(DEFAULT_TOLERANCES, 0.)
    assert metrics_pass(values)

    for invalid in (None, float('nan'), float('inf'), -.1, 1.):
        assert not metrics_pass(values | {'eta_rms': invalid})
        assert not metrics_pass(values | {'mu_rms': invalid})

    assert not metrics_pass(values | {'reliable': False})
    assert not metrics_pass({'eta_rms': 0.})


def test_rank_and_numerical_inputs_are_validated():
    adapter = make_adapter()
    args = (adapter.laplace, adapter.summaries)
    for options in ({'initial_rank': 0}, {'max_rank': 12},
                    {'required_passes': 1}, {'tolerances': {'bad': 1}},
                    {'tolerances': {'eta_rms': 0}}, {'maxiter': 0}):
        with pytest.raises(ValueError):
            AdaptiveRankVBC(*args, **options)
