"""Diagonal look-ahead and verified adaptive-rank VBC-2 selection."""
import operator
import time

import numpy as np
import scipy.sparse as ss

from .basis import SpatialBasis
from .sparse_covariance import SelectedCovariance
from .variational import VariationalCorrection


DEFAULT_TOLERANCES = dict(mu_rms=.02, mu_q95=.05,
                          eta_rms=.02, eta_q95=.05,
                          regional_mean_max=.05,
                          regional_quantile_max=.05,
                          station_upper_q95=.10)


def metrics_pass(metrics, tolerances=None):
    """Check joint-field and functional rank stability tolerances."""
    tolerances = DEFAULT_TOLERANCES if tolerances is None else tolerances
    if not metrics.get('reliable', True):
        return False

    for name, tolerance in tolerances.items():
        value = metrics.get(name)
        if (value is None or not np.isfinite(value) or value < 0
                or value > tolerance):
            return False

    return True


def omitted_diagnostics(problem, result, omitted_basis, precision=None):
    """Compute omitted gradients and diagonal curvature without a full Hessian.

    Parameters
    ----------
    problem : package.l_mq_vbc.VariationalCorrection
        Converged current-rank objective with conditional station quadrature.
    result : package.l_mq_vbc.CorrectionResult
        Current coefficients and joint mesh/station mean shifts.
    omitted_basis : (m, k) np.ndarray
        Next k nested mesh directions, excluding the fitted directions.
    precision : (2*m, 2*m) scipy.sparse.spmatrix, optional
        Joint modal prior precision; computed from the model if omitted.

    Returns
    -------
    diagnostics : dict
        Omitted gradient, Hessian diagonal, diagonal Newton proposal and
        objective-gain heuristic. Invalid curvature is flagged and receives
        no positive-curvature score. No k-by-k curvature matrix is formed.
    """
    started = time.perf_counter()
    omitted_basis = np.asarray(omitted_basis, dtype=float)
    if (omitted_basis.ndim != 2 or omitted_basis.shape[0] != problem.model.n
            or not omitted_basis.shape[1]
            or not np.isfinite(omitted_basis).all()):
        raise ValueError('Omitted basis must have finite mesh directions')

    n = problem.model.n
    if precision is None:
        precision = ss.block_diag(problem.model.precisions(problem.theta)[0],
                                   format='csc')
    precision = ss.csc_matrix(precision)
    if precision.shape != (2 * n, 2 * n):
        raise ValueError('Joint prior precision must have shape (2m,2m)')
    if (result.shift.shape != (2 * n,)
            or result.station_shift.shape != (problem.model.B.shape[0], 2)):
        raise ValueError('Joint field/station shifts have incorrect shapes')

    _, scores, curvature = problem.engine.evaluate(
        problem.mu_nodes + result.station_shift[:, 0, None],
        problem.eta_nodes + result.station_shift[:, 1, None], problem.xi)
    station_basis = np.asarray(problem.model.B @ omitted_basis)
    mean = problem.mode + result.shift
    residual = precision @ mean + np.concatenate([
        problem.model.B.T @ scores[:, field] for field in range(2)])
    gradient = np.concatenate([omitted_basis.T @ residual[field*n:(field+1)*n]
                               for field in range(2)])
    diagonal = np.concatenate([
        np.einsum('ij,ij->j', omitted_basis,
                  precision[field*n:(field+1)*n, field*n:(field+1)*n]
                  @ omitted_basis)
        + (station_basis**2).T @ curvature[:, field, field]
        for field in range(2)])
    valid = np.isfinite(gradient) & np.isfinite(diagonal) & (diagonal > 0)
    step = np.zeros_like(gradient)
    step[valid] = -gradient[valid] / diagonal[valid]
    gains = np.zeros_like(gradient)
    gains[valid] = .5 * gradient[valid]**2 / diagonal[valid]

    absolute_scores = abs(scores).sum(axis=1)
    total_score = float(absolute_scores.sum())
    ordered = np.sort(absolute_scores)
    concentration = dict(
        absolute_station_score_sum=total_score,
        maximum_station_score_share=(float(ordered[-1] / total_score)
                                     if total_score else 0.0),
        top10_station_score_share=(float(ordered[-10:].sum() / total_score)
                                   if total_score else 0.0),
        maximum_station_score_index=int(np.argmax(absolute_scores)))
    return dict(
        gradient=gradient, diagonal_hessian=diagonal,
        valid_curvature=valid, coefficient_step=step,
        station_step=np.column_stack([
            station_basis @ part for part in np.split(step, 2)]),
        predicted_objective_gain=float(gains.sum()),
        invalid_curvature_count=int((~valid).sum()),
        prediction_reliable=bool(valid.all() and np.isfinite(step).all()
                                 and np.isfinite(gains).all()),
        station_scores=scores, score_concentration=concentration,
        full_omitted_hessian_formed=False,
        lookahead_s=time.perf_counter() - started)


class ARVBCResult:
    """Adaptive VBC-2 fits and distinct rank/numerical convergence outcomes."""

    def __init__(self, rank_fits, history, lookaheads, numerical_reports,
                 candidate_rank, selected_rank, rank_converged,
                 numerically_reliable, status, timing, holdout_reports=None):
        self.rank_fits = dict(rank_fits)
        self.fitted_ranks = list(rank_fits)
        self.history = list(history)
        self.lookaheads = list(lookaheads)
        self.numerical_reports = list(numerical_reports)
        self.holdout_reports = ([] if holdout_reports is None
                                else list(holdout_reports))

        self.last_rank = self.fitted_ranks[-1]
        self.last_fit = rank_fits[self.last_rank]
        self.candidate_rank = candidate_rank
        self.selected_rank = selected_rank
        self.selected_fit = (rank_fits[selected_rank]
                             if selected_rank is not None else None)
        self.rank_converged = bool(rank_converged)
        self.numerically_reliable = bool(numerically_reliable)
        self.status = status
        self.timing = dict(timing)


class AdaptiveRankVBC:
    """Select spatial VBC-2 rank using diagonal predictions and verified fits.

    Each enlargement keeps the same surrogate objective and nested spatial
    dictionary. Two successive verified doublings must satisfy all
    posterior-functional tolerances. A separate numerical-reliability
    callback must pass before any rank is certified as selected. The core
    consumes approximation summaries only and never imports MCMC data.

    Parameters
    ----------
    laplace : package.l_mq.LaplaceGEV
        Sparse spatial GEV Laplace backend.
    summaries : object
        Prepared approximation-only provider exposing compare(old_shift,
        new_shift, predicted=False). The scalar metric keys are those
        in DEFAULT_TOLERANCES; reliable=False prevents a stopping pass.
    fit : package.l_mq.LaplaceResult, optional
        Existing MQ fit; otherwise use laplace.result or fit the backend.
    initial_rank, max_rank : int
        Initial correction rank and final permitted doubled rank.
    tolerances : dict, optional
        Overrides for the predefined stability tolerances.
    required_passes : int
        Required consecutive passing doublings; at least two.
    covariance : (n, 2, 2) np.ndarray, optional
        Conditional station covariance blocks, otherwise selected sparsely.
    basis : object, optional
        Deterministic nested dictionary exposing matrix(rank).
    numerical_check : callable, optional
        Called as numerical_check(adapter, fit_result, rank). Returns a
        dictionary containing passed and status, plus optional diagnostics.
        Without this callback no selected rank is certified.
    maxiter : int
        Maximum low-rank Newton iterations per fit.
    optimization_tolerance : float
        Maximum absolute coefficient-gradient tolerance.
    **objective_options : dict
        Settings passed unchanged to VariationalCorrection at every rank.
    """

    def __init__(self, laplace, summaries, fit=None, initial_rank=16,
                 max_rank=256, tolerances=None, required_passes=2,
                 covariance=None, basis=None, numerical_check=None,
                 maxiter=80, optimization_tolerance=1e-5,
                 **objective_options):
        self.laplace = laplace
        self.summaries = summaries
        self.fit = fit if fit is not None else getattr(laplace, 'result', None)
        self.initial_rank = operator.index(initial_rank)
        self.max_rank = operator.index(max_rank)
        self.required_passes = operator.index(required_passes)
        self.maxiter = operator.index(maxiter)
        self.optimization_tolerance = float(optimization_tolerance)

        if self.initial_rank < 1 or self.max_rank < self.initial_rank:
            raise ValueError('Ranks must be positive and max >= initial')
        ratio, remainder = divmod(self.max_rank, self.initial_rank)
        if remainder or ratio & (ratio - 1):
            raise ValueError('Maximum rank must be a doubled initial rank')
        if self.required_passes < 2:
            raise ValueError('At least two verified doublings are required')
        if (self.maxiter < 1 or not np.isfinite(self.optimization_tolerance)
                or self.optimization_tolerance <= 0):
            raise ValueError('Use positive optimization limits')

        self.tolerances = DEFAULT_TOLERANCES.copy()
        if tolerances is not None:
            if set(tolerances) - set(self.tolerances):
                raise ValueError('Unknown adaptive stopping tolerance')
            self.tolerances.update(tolerances)
        if any(not np.isfinite(v) or v <= 0
               for v in self.tolerances.values()):
            raise ValueError('Stopping tolerances must be positive and finite')

        self.covariance = covariance
        self.basis = basis
        self.numerical_check = numerical_check
        self.objective_options = dict(objective_options)
        self.prior_precision = None

        self.rank_fits = {}
        self.problems = {}
        self.history = []
        self.lookaheads = []
        self.numerical_reports = []
        self.holdout_reports = []
        self.result = None
        self.prepare_s = None

    def prepare(self):
        started = time.perf_counter()
        if self.fit is None:
            self.fit = self.laplace.fit()

        if self.covariance is None:
            selected = SelectedCovariance(self.fit.field_factor)
            self.covariance = selected.projected_covariance(self.laplace.model)
        if self.basis is None:
            vertices = self.laplace.model.source.mesh.vertices
            self.basis = SpatialBasis(vertices, max_rank=self.max_rank)
        if self.prior_precision is None:
            self.prior_precision = ss.block_diag(
                self.laplace.model.precisions(self.fit.theta_mean)[0],
                format='csc')

        self.prepare_s = time.perf_counter() - started
        return self

    def make_problem(self, rank, **overrides):
        """Build a correction objective without altering fitted-rank state."""
        if self.prior_precision is None:
            self.prepare()

        options = dict(self.objective_options, **overrides)
        return VariationalCorrection(
            self.laplace.model, self.fit.theta_mean, self.fit.field_mean,
            self.covariance, self.basis.matrix(rank), **options)

    def _fit_rank(self, rank, initial):
        started = time.perf_counter()
        problem = self.make_problem(rank)
        result = problem.fit(initial=initial, maxiter=self.maxiter,
                              tolerance=self.optimization_tolerance)
        _, _, H = problem.evaluate(result.coefficients, hessian=True)
        minimum = float(np.linalg.eigvalsh(H)[0])
        result.report.update(fit_wall_s=time.perf_counter() - started,
                             final_hessian_minimum_eigenvalue=minimum)
        if not result.report['converged'] or minimum <= 0:
            raise RuntimeError(f'Rank {rank} did not reach a checked minimum: '
                               + str(result.report))

        self.rank_fits[rank] = result
        self.problems[rank] = problem
        return result

    def _numerical_report(self, result, rank):
        started = time.perf_counter()
        if self.numerical_check is None:
            report = dict(passed=False, status='not_checked')
        else:
            report = dict(self.numerical_check(self, result, rank))
            if 'passed' not in report or 'status' not in report:
                raise ValueError('Numerical callback needs passed and status')

        report.update(rank=rank,
                       numerical_check_s=time.perf_counter() - started)
        self.numerical_reports.append(report)
        return report

    @staticmethod
    def _embed_coefficients(coefficients, rank, larger):
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (2 * rank,):
            raise ValueError('Joint coefficients must have length 2*rank')

        initial = np.zeros((2, larger))
        initial[:, :rank] = coefficients.reshape(2, rank)
        return initial.ravel()

    def verify_holdout(self, result, rank, progress=True):
        """Verify another doubling and retain its fit for possible reuse."""
        larger = 2 * rank
        if larger > self.max_rank:
            report = dict(rank=rank, holdout_rank=None, passed=False,
                           status='unavailable_maximum_rank')
            self.holdout_reports.append(report)
            return None, report

        expanded = self.basis.matrix(larger)
        if not np.array_equal(expanded[:, :rank], self.problems[rank].basis):
            raise ValueError('Correction basis must be exactly nested')
        if progress:
            print(f'AR-VBC independent holdout {rank}->{larger}', flush=True)

        initial = self._embed_coefficients(result.coefficients, rank, larger)
        enlarged = self._fit_rank(larger, initial)
        embedding_error = abs(enlarged.report['initial_objective']
                              - result.report['final_objective'])
        actual_gain = (result.report['final_objective']
                       - enlarged.report['final_objective'])
        if embedding_error > 1e-6 or actual_gain < -1e-6:
            raise RuntimeError('Holdout changed the nested objective')

        started = time.perf_counter()
        metrics = self.summaries.compare(result.station_shift,
                                          enlarged.station_shift)
        summary_s = time.perf_counter() - started
        passed = metrics_pass(metrics, self.tolerances)
        report = dict(rank=rank, holdout_rank=larger, passed=passed,
                       status='passed' if passed else 'failed',
                       metrics=metrics,
                       actual_objective_gain=float(actual_gain),
                       warm_start_objective_error=float(embedding_error),
                       fit_s=enlarged.report['fit_wall_s'],
                       summary_s=summary_s)
        self.holdout_reports.append(report)
        return enlarged, report

    def run(self, progress=True, callback=None, verify_holdout=False):
        """Fit verified rank doublings without using any external reference.

        Returns
        -------
        result : ARVBCResult
            selected_rank is None unless both successive rank stability and
            numerical reliability pass. candidate_rank records the first
            fixed-surrogate rank plateau, even if reliability fails later.
            With verify_holdout=True one further doubling must also pass;
            failed holdout fits resume the ladder without being refitted.
        """
        if self.rank_fits:
            raise RuntimeError('Use a new adapter for a new selection run')

        started = time.perf_counter()
        self.prepare()
        rank = self.initial_rank
        if progress:
            print(f'AR-VBC fitting initial rank {rank}', flush=True)

        current = self._fit_rank(rank, np.zeros(2 * rank))
        consecutive = 0
        candidate_rank, selected_rank = None, None
        last_rank_pass = False
        numerical_reliable = False
        status = 'max_rank_reached'
        if callback is not None:
            callback(self, rank, current, None)

        while rank < self.max_rank:
            larger = rank * 2
            prediction_started = time.perf_counter()
            expanded_basis = self.basis.matrix(larger)
            if not np.array_equal(expanded_basis[:, :rank],
                                  self.problems[rank].basis):
                raise ValueError('Correction basis must be exactly nested')

            omitted = expanded_basis[:, rank:]
            lookahead = omitted_diagnostics(self.problems[rank], current,
                                             omitted, self.prior_precision)
            predicted_metrics = self.summaries.compare(
                current.station_shift,
                current.station_shift + lookahead['station_step'],
                predicted=True)
            prediction_trusted = (lookahead['prediction_reliable']
                                  and predicted_metrics.get('reliable', True))
            predicted_pass = (prediction_trusted
                              and metrics_pass(predicted_metrics,
                                               self.tolerances))
            lookahead.update(rank=rank, next_rank=larger,
                              predicted_metrics=predicted_metrics,
                              prediction_trusted=prediction_trusted,
                              expansion_reason=('verified_stopping_check'
                                                if predicted_pass else
                                                'predicted_refinement'))
            prediction_s = time.perf_counter() - prediction_started
            self.lookaheads.append(lookahead)
            if progress:
                print(f'AR-VBC {rank}->{larger}: predicted objective gain '
                      f'{lookahead["predicted_objective_gain"]:.6g}; '
                      f'{lookahead["expansion_reason"]}', flush=True)

            initial = self._embed_coefficients(current.coefficients, rank,
                                                larger)
            enlarged = self._fit_rank(larger, initial)
            embedding_error = abs(enlarged.report['initial_objective']
                                  - current.report['final_objective'])
            if embedding_error > 1e-6:
                raise RuntimeError('Nested warm start changed the objective')

            summary_started = time.perf_counter()
            actual_metrics = self.summaries.compare(current.station_shift,
                                                      enlarged.station_shift)
            verification_summary_s = time.perf_counter() - summary_started
            actual_gain = (current.report['final_objective']
                           - enlarged.report['final_objective'])
            if actual_gain < -1e-6:
                raise RuntimeError('Nested enlargement increased objective')

            last_rank_pass = metrics_pass(actual_metrics, self.tolerances)
            consecutive = consecutive + 1 if last_rank_pass else 0
            row = dict(
                rank=rank, next_rank=larger,
                predicted_objective_gain=lookahead['predicted_objective_gain'],
                actual_objective_gain=float(actual_gain),
                predicted_metrics=predicted_metrics,
                actual_metrics=actual_metrics,
                prediction_trusted=prediction_trusted,
                invalid_curvature_count=lookahead['invalid_curvature_count'],
                expansion_reason=lookahead['expansion_reason'],
                rank_tolerances_passed=last_rank_pass,
                consecutive_passes=consecutive, prediction_s=prediction_s,
                fit_s=enlarged.report['fit_wall_s'],
                verification_summary_s=verification_summary_s,
                warm_start_objective_error=float(embedding_error),
                likelihood_score_concentration=lookahead[
                    'score_concentration'])
            self.history.append(row)
            rank, current = larger, enlarged
            if callback is not None:
                callback(self, rank, current, row)

            if consecutive >= self.required_passes or rank == self.max_rank:
                numerical = self._numerical_report(current, rank)
                numerical_reliable = bool(numerical['passed'])
                row['numerical_status'] = numerical['status']
                if consecutive >= self.required_passes:
                    if candidate_rank is None:
                        candidate_rank = rank
                    if numerical_reliable:
                        if verify_holdout:
                            held_out, verification = self.verify_holdout(
                                current, rank, progress=progress)
                            if not verification['passed']:
                                if held_out is None:
                                    status = 'holdout_unavailable'
                                    break

                                rank = verification['holdout_rank']
                                current, consecutive = held_out, 0
                                if callback is not None:
                                    callback(self, rank, current, verification)
                                continue

                        selected_rank, status = rank, 'converged'
                        break

            if progress:
                print(f'AR-VBC rank {rank}: rank tolerances '
                      f'{"pass" if last_rank_pass else "fail"}, '
                      f'consecutive passes {consecutive}', flush=True)

        rank_converged = consecutive >= self.required_passes
        last_checked_rank = (self.numerical_reports[-1]['rank']
                             if self.numerical_reports else None)
        if rank == self.max_rank and last_checked_rank != rank:
            numerical_reliable = bool(self._numerical_report(current,
                                                              rank)['passed'])
        if (selected_rank is None and rank_converged
                and status != 'holdout_unavailable'):
            status = ('numerical_not_checked' if self.numerical_check is None
                      else 'numerically_sensitive')

        timing = dict(prepare_s=self.prepare_s,
                      optimization_s=sum(item.report['fit_wall_s']
                                         for item in self.rank_fits.values()),
                      lookahead_and_prediction_s=sum(row['prediction_s']
                                                     for row in self.history),
                      verified_summary_s=sum(row['verification_summary_s']
                                             for row in self.history),
                      holdout_summary_s=sum(row.get('summary_s', 0.)
                                            for row in self.holdout_reports),
                      numerical_checks_s=sum(row['numerical_check_s']
                                            for row in self.numerical_reports),
                      total_selection_s=time.perf_counter() - started)
        self.result = ARVBCResult(
            self.rank_fits, self.history, self.lookaheads,
            self.numerical_reports, candidate_rank, selected_rank,
            rank_converged, numerical_reliable, status, timing,
            self.holdout_reports)
        return self.result
