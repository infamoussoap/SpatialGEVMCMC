"""Joint full-rank variational mean correction with sparse Newton steps."""
import operator
import time

import numpy as np
import scipy.sparse as ss

from package.l_mq.sparse import SparseFactor
from .variational import QuadratureEngine, _ENGINE_CACHE


class SparseCorrectionResult:
    """Joint residual-field shift and its station projection."""

    def __init__(self, field_shift, interpolation, report):
        self.field_shift = np.asarray(field_shift, dtype=float).copy()
        self.coefficients = self.field_shift.copy()
        self.shift = self.field_shift
        n = interpolation.shape[1]
        self.station_shift = np.column_stack((
            interpolation @ self.field_shift[:n],
            interpolation @ self.field_shift[n:]))
        self.report = report


class SparseVariationalCorrection:
    """Optimize both field means at fixed conditional covariance.

    The objective is the Gaussian prior quadratic plus the quadrature
    expectation of the finite negative log-likelihood continuation. Its
    sparse Hessian contains both predictor curvatures and their cross term.
    The entropy and prior covariance traces are constant and omitted.

    Parameters
    ----------
    centered_model : package.l_mq.model.CenteredGEV
        Spatial posterior with sparse field precisions and interpolation.
    theta : (5,) np.ndarray
        Fixed modal hyperparameters, including the linked shape coordinate.
    mode : (2 * m,) np.ndarray
        Conditional residual mode, location followed by log-scale.
    covariance : (n, 2, 2) np.ndarray
        Fixed conditional Gaussian station covariance blocks.
    quadrature_order, continuation_width, penalty, exponential_limit
        Settings of the Gaussian expectation and finite continuation.
    engine : package.l_mq_vbc.QuadratureEngine, optional
        Shared evaluator with identical model and numerical settings.

    References
    ----------
    van Niekerk and Rue, Low-rank Variational Bayes correction to the
    Laplace method, JMLR, 2024. https://jmlr.org/papers/v25/21-1405.html
    """

    def __init__(self, centered_model, theta, mode, covariance,
                 quadrature_order=9, continuation_width=.02, penalty=1.,
                 exponential_limit=20., engine=None):
        started = time.perf_counter()
        self.model = centered_model
        self.theta = np.asarray(theta, dtype=float).copy()
        self.mode = np.asarray(mode, dtype=float).copy()
        self.n = centered_model.n
        self.rank = 2 * self.n
        self.dimension = self.rank
        if self.theta.shape != (5,) or self.mode.shape != (self.rank,):
            raise ValueError('Incorrect hyperparameter or field dimensions')
        if not all(np.isfinite(array).all() for array in (self.theta,
                                                         self.mode)):
            raise ValueError('Hyperparameters and field modes must be finite')

        settings = (quadrature_order, continuation_width, penalty,
                    exponential_limit)
        if engine is None:
            cache = _ENGINE_CACHE.setdefault(centered_model, {})
            if settings not in cache:
                cache[settings] = QuadratureEngine(centered_model, *settings)
            engine = cache[settings]

        self.engine = engine
        actual = (self.engine.order, self.engine.width, self.engine.penalty,
                  self.engine.exponential_limit)
        if self.engine.model is not centered_model or actual != settings:
            raise ValueError('The engine uses a different model or settings')

        self.interpolation = ss.csr_matrix(centered_model.B)
        self.prior_blocks = centered_model.precisions(self.theta)[0]
        self.prior_precision = ss.block_diag(self.prior_blocks, format='csc')
        self.prior_linear = np.asarray(self.prior_precision @ self.mode)
        self.station_means = centered_model.parameters(self.mode,
                                                       self.theta)[:, :2]
        self.mu_nodes, self.eta_nodes = self.engine.prepare(
            self.station_means, covariance)
        maximum = centered_model.source.xi_config.xi_max
        self.xi = float(maximum * np.tanh(self.theta[4]))

        self.setup_s = time.perf_counter() - started
        self.last_coefficients = None
        self.last_value = None
        self.last_gradient = None
        self.last_hessian = None
        self.result = None

    def evaluate(self, coefficients, hessian=False):
        """Evaluate the mean-dependent surrogate and sparse derivatives."""
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (self.rank,) or not np.isfinite(
                coefficients).all():
            raise ValueError('coefficients must be a finite 2m nodal vector')

        if self.last_coefficients is None or not np.array_equal(
                coefficients, self.last_coefficients):
            station_shift = np.column_stack((
                self.interpolation @ coefficients[:self.n],
                self.interpolation @ coefficients[self.n:]))
            nll, scores, curvature = self.engine.evaluate(
                self.mu_nodes + station_shift[:, 0, None],
                self.eta_nodes + station_shift[:, 1, None], self.xi)
            product = self.prior_precision @ coefficients
            value = (nll + self.prior_linear @ coefficients
                     + .5 * coefficients @ product)
            gradient = self.prior_linear + product + np.concatenate([
                self.interpolation.T @ scores[:, field] for field in range(2)])
            blocks = [[None, None], [None, None]]
            for first in range(2):
                for second in range(2):
                    weighted = self.interpolation.multiply(
                        curvature[:, first, second, None])
                    block = self.interpolation.T @ weighted
                    blocks[first][second] = (block + self.prior_blocks[first]
                                              if first == second else block)

            H = ss.bmat(blocks, format='csc')
            H = (H + H.T) * .5
            H.eliminate_zeros()
            if (not np.isfinite(value) or not np.isfinite(gradient).all()
                    or not np.isfinite(H.data).all()):
                raise FloatingPointError('Nonfinite joint VBC objective')

            self.last_coefficients = coefficients.copy()
            self.last_value = float(value)
            self.last_gradient = np.asarray(gradient)
            self.last_hessian = H

        result = self.last_value, self.last_gradient.copy()
        return (*result, self.last_hessian.copy()) if hessian else result

    def _factor_direction(self, H, gradient):
        damping = 0.
        metric = np.maximum(abs(H.diagonal()), 1e-10)
        for _ in range(20):
            trial = H if damping == 0 else H + ss.diags(damping * metric)
            try:
                factor = SparseFactor(trial)
                return factor.solve(gradient), factor, damping
            except np.linalg.LinAlgError:
                damping = 1e-6 if damping == 0 else 10 * damping

        raise RuntimeError('Could not obtain a positive joint Newton system')

    def fit(self, initial=None, maxiter=100, tolerance=1e-5, progress=True):
        """Minimize the surrogate with sparse safeguarded Newton steps.

        Parameters
        ----------
        initial : (2 * m,) np.ndarray, optional
            Initial joint nodal shift, zero by default.
        maxiter : int
            Maximum number of accepted Newton iterations.
        tolerance : float
            Maximum absolute physical gradient entry at convergence.
        progress : bool
            Print accepted iterations and numerical termination.
        """
        maxiter = operator.index(maxiter)
        if maxiter < 1 or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Use positive maxiter and tolerance')

        started = time.perf_counter()
        evaluations = self.engine.evaluations
        quadrature_s = self.engine.evaluation_s
        coefficients = (np.zeros(self.rank) if initial is None
                        else np.asarray(initial, dtype=float).copy())
        value, gradient, H = self.evaluate(coefficients, hessian=True)
        initial_value = value
        initial_gradient = float(np.max(abs(gradient)))
        first_evaluation_s = time.perf_counter() - started
        history = []
        converged, termination = False, 'iteration_limit'
        damping_steps, backtracks, iterations = 0, 0, 0
        factorization_s, decrement = 0., None

        for iteration in range(maxiter):
            factor_started = time.perf_counter()
            step, factor, damping = self._factor_direction(H, gradient)
            factorization_s += time.perf_counter() - factor_started
            gradient_inf = float(np.max(abs(gradient)))
            slope = float(gradient @ step)
            decrement = slope
            if gradient_inf <= tolerance:
                converged = damping == 0
                termination = ('gradient_tolerance' if converged else
                               'stationary_nonpositive_hessian')
                break

            damping_steps += int(damping > 0)
            if not np.isfinite(slope) or slope <= 0:
                termination = 'invalid_newton_direction'
                break

            accepted = False
            for backtrack in range(35):
                scale = .5**backtrack
                candidate = coefficients - scale * step
                try:
                    candidate_value, candidate_gradient, candidate_H = (
                        self.evaluate(candidate, hessian=True))
                except FloatingPointError:
                    continue

                threshold = value - 1e-4 * scale * slope
                allowance = 16 * np.finfo(float).eps * max(abs(value), 1)
                if candidate_value <= threshold + allowance:
                    coefficients = candidate
                    value, gradient, H = (candidate_value, candidate_gradient,
                                          candidate_H)
                    accepted = True
                    backtracks += backtrack
                    iterations = iteration + 1
                    record = dict(iteration=iterations, objective=float(value),
                                  gradient_inf=float(np.max(abs(gradient))),
                                  damping=float(damping), step_scale=scale,
                                  newton_decrement=slope,
                                  elapsed_s=time.perf_counter() - started)
                    history.append(record)
                    if progress:
                        print('Joint VBC iteration '
                              f'{iterations}: objective={value:.10g}, '
                              f'gradient={record["gradient_inf"]:.3g}, '
                              f'scale={scale:.3g}, damping={damping:.3g}, '
                              f'{record["elapsed_s"]:.1f}s', flush=True)
                    break

            if not accepted:
                termination = 'line_search_failed'
                break

        gradient_inf = float(np.max(abs(gradient)))
        try:
            factor_started = time.perf_counter()
            final_factor = SparseFactor(H)
            factorization_s += time.perf_counter() - factor_started
            minimum_pivot = float(final_factor.diagonal.min())
            factor_error = final_factor.factor_error
            final_step = final_factor.solve(gradient)
            decrement = float(gradient @ final_step)
            scaled_gradient = float(np.max(abs(gradient) / np.sqrt(
                np.maximum(H.diagonal(), np.finfo(float).tiny))))
        except np.linalg.LinAlgError:
            minimum_pivot, factor_error, scaled_gradient = None, None, None

        if gradient_inf <= tolerance and minimum_pivot is not None:
            converged, termination = True, 'gradient_tolerance'
        report = dict(
            converged=converged, termination=termination, rank=self.rank,
            rank_per_field=self.n, optimization_dimension=self.rank,
            correction_fields=['mu', 'eta'],
            quadrature_order=self.engine.order,
            continuation_width=self.engine.width, penalty=self.engine.penalty,
            exponential_limit=self.engine.exponential_limit,
            iterations=iterations,
            evaluations=self.engine.evaluations - evaluations,
            initial_objective=float(initial_value),
            final_objective=float(value),
            objective_reduction=float(initial_value - value),
            initial_gradient_inf=initial_gradient, gradient_inf=gradient_inf,
            gradient_tolerance=float(tolerance),
            scaled_gradient_inf=scaled_gradient, newton_decrement=decrement,
            temporary_damping_steps=damping_steps, backtracks=backtracks,
            coefficient_norm=float(np.linalg.norm(coefficients)),
            maximum_abs_shift=float(np.max(abs(coefficients))),
            setup_s=self.setup_s, first_evaluation_s=first_evaluation_s,
            quadrature_s=self.engine.evaluation_s - quadrature_s,
            factorization_and_solve_s=factorization_s,
            optimization_s=time.perf_counter() - started,
            final_hessian_minimum_pivot=minimum_pivot,
            factor_relative_error=factor_error, hessian_nnz=int(H.nnz),
            hessian_storage='scipy.sparse.csc_matrix',
            dense_mesh_hessian_formed=False, covariance_updated=False,
            hyperparameters_updated=False, mcmc_used_for_fitting=False,
            objective='joint_mean_smooth_surrogate_fixed_covariance',
            history=history)
        if progress:
            print(f'Joint VBC: {termination}; gradient={gradient_inf:.3g}',
                  flush=True)
        self.result = SparseCorrectionResult(coefficients, self.interpolation,
                                            report)
        return self.result
