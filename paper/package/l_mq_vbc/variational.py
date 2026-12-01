"""Joint variational correction of Gaussian location and log-scale means."""
import operator
import time
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from .continuation import gev_logpdf_continued


jax.config.update('jax_enable_x64', True)
_ENGINE_CACHE = weakref.WeakKeyDictionary()


class QuadratureEngine:
    """Integrate station losses and both predictor derivatives.

    Parameters
    ----------
    centered_model : package.l_mq.model.CenteredGEV
        Observation design and interpolation for the fitted model.
    quadrature_order : int
        Number of Gauss-Hermite points in each predictor dimension.
    continuation_width, penalty, exponential_limit : float
        Settings of the finite likelihood continuation.
    log_likelihood : callable, optional
        Smooth scalar log likelihood (y, mu, eta, xi), for exact checks.
    """

    def __init__(self, centered_model, quadrature_order=9,
                 continuation_width=.02, penalty=1., exponential_limit=20.,
                 log_likelihood=None):
        self.model = centered_model
        self.order = operator.index(quadrature_order)
        self.width = float(continuation_width)
        self.penalty = float(penalty)
        self.exponential_limit = float(exponential_limit)
        if self.order < 2:
            raise ValueError('quadrature_order must be at least two')
        if not 0 < self.width < 1 or not np.isfinite(self.width):
            raise ValueError('continuation_width must be finite in (0, 1)')
        if not np.isfinite(self.penalty) or self.penalty < 0:
            raise ValueError('penalty must be nonnegative and finite')
        if (not np.isfinite(self.exponential_limit)
                or self.exponential_limit <= 0):
            raise ValueError('exponential_limit must be positive and finite')

        self.log_likelihood = log_likelihood
        self.evaluations = 0
        self.evaluation_s = 0.
        nodes, weights = np.polynomial.hermite.hermgauss(self.order)
        first, second = np.meshgrid(nodes, nodes, indexing='ij')
        self.nodes = np.sqrt(2) * np.column_stack((first.ravel(),
                                                 second.ravel()))
        self.weights = np.outer(weights, weights).ravel() / np.pi
        self._evaluate = self._build_kernel()

    def _build_kernel(self):
        source = self.model.source
        values = jnp.asarray(source.data.values)
        indices = jnp.asarray(source.data.station_index)
        n_stations = source.n_stations
        batch_size = 16
        padding = (-len(self.weights)) % batch_size
        weights = jnp.asarray(np.pad(self.weights, (0, padding)))
        width, penalty = self.width, self.penalty
        limit, log_likelihood = self.exponential_limit, self.log_likelihood

        def nll(p, y, xi):
            if log_likelihood is not None:
                return -log_likelihood(y, p[0], p[1], xi)
            return -gev_logpdf_continued(y, p[0], p[1], xi, width,
                                         penalty, limit)

        value_gradient = jax.value_and_grad(nll)
        hessian = jax.hessian(nll)

        def local_terms(p, y, xi):
            value, gradient = value_gradient(p, y, xi)
            return value, gradient, hessian(p, y, xi)

        across_nodes = jax.vmap(local_terms, in_axes=(0, None, None))
        across_observations = jax.vmap(across_nodes,
                                      in_axes=(0, 0, None))

        def evaluate(mu, eta, xi):
            mu = jnp.pad(mu, ((0, 0), (0, padding)))
            eta = jnp.pad(eta, ((0, 0), (0, padding)))
            initial = (jnp.asarray(0.), jnp.zeros((n_stations, 2)),
                       jnp.zeros((n_stations, 2, 2)))

            def add_batch(index, accumulated):
                start = index * batch_size
                mu_batch = jax.lax.dynamic_slice(mu, (0, start),
                                                 (n_stations, batch_size))
                eta_batch = jax.lax.dynamic_slice(eta, (0, start),
                                                  (n_stations, batch_size))
                weight = jax.lax.dynamic_slice(weights, (start,),
                                               (batch_size,))
                predictors = jnp.stack((mu_batch, eta_batch), axis=2)
                terms = across_observations(predictors[indices], values, xi)
                loss = terms[0] @ weight
                gradient = jnp.einsum('obg,b->og', terms[1], weight)
                curvature = jnp.einsum('obgh,b->ogh', terms[2], weight)
                gradient = jax.ops.segment_sum(gradient, indices, n_stations)
                curvature = jax.ops.segment_sum(curvature, indices,
                                                n_stations)
                return (accumulated[0] + loss.sum(),
                        accumulated[1] + gradient,
                        accumulated[2] + curvature)

            return jax.lax.fori_loop(0, len(weights) // batch_size,
                                     add_batch, initial)

        return jax.jit(evaluate)

    def prepare(self, means, covariance):
        """Return correlated Gaussian predictor nodes for each station."""
        means = np.asarray(means, dtype=float)
        covariance = np.asarray(covariance, dtype=float)
        n = self.model.source.n_stations
        if means.shape != (n, 2) or covariance.shape != (n, 2, 2):
            raise ValueError('Expected station means and (N, 2, 2) covariance')
        if not np.isfinite(means).all() or not np.isfinite(covariance).all():
            raise ValueError('Gaussian moments must be finite')
        if not np.allclose(covariance, covariance.swapaxes(1, 2),
                           rtol=1e-10, atol=1e-12):
            raise ValueError('Station covariance must be symmetric')
        if np.linalg.eigvalsh(covariance).min() < -1e-10:
            raise ValueError('Station covariance must be nonnegative definite')

        mu_sd = np.sqrt(np.maximum(covariance[:, 0, 0], 0))
        cross = np.divide(covariance[:, 1, 0], mu_sd,
                          out=np.zeros_like(mu_sd), where=mu_sd > 0)
        eta_sd = np.sqrt(np.maximum(covariance[:, 1, 1] - cross**2, 0))
        mu = means[:, 0, None] + mu_sd[:, None] * self.nodes[:, 0]
        eta = (means[:, 1, None] + cross[:, None] * self.nodes[:, 0]
               + eta_sd[:, None] * self.nodes[:, 1])
        return mu, eta

    def evaluate(self, mu, eta, xi):
        """Return expected loss, station scores, and 2-by-2 curvatures."""
        started = time.perf_counter()
        terms = self._evaluate(jnp.asarray(mu), jnp.asarray(eta), xi)
        result = float(terms[0]), np.asarray(terms[1]), np.asarray(terms[2])
        self.evaluation_s += time.perf_counter() - started
        self.evaluations += 1
        return result


class CorrectionResult:
    """Low-rank joint coefficients and their physical mean shifts."""

    def __init__(self, coefficients, basis, station_basis, report):
        self.coefficients = np.asarray(coefficients, dtype=float).copy()
        rank = basis.shape[1]
        self.shift = np.concatenate((basis @ self.coefficients[:rank],
                                     basis @ self.coefficients[rank:]))
        self.field_shift = self.shift
        self.station_shift = np.column_stack((
            station_basis @ self.coefficients[:rank],
            station_basis @ self.coefficients[rank:]))
        self.report = report


class VariationalCorrection:
    """Optimize both Gaussian field means in a shared spatial basis.

    An m-by-r basis supplies r directions per field. Coefficients are
    ordered as the r location coefficients followed by r log-scale
    coefficients. Conditional covariance and modal hyperparameters stay
    fixed. The finite likelihood continuation defines a surrogate objective.

    Parameters
    ----------
    centered_model : package.l_mq.model.CenteredGEV
        Centered model with sparse precision and station interpolation.
    theta : (5,) np.ndarray
        Fixed modal hyperparameters, including linked shape.
    mode : (2 * m,) np.ndarray
        Residual field mode, location followed by log-scale.
    covariance : (n, 2, 2) np.ndarray
        Conditional Gaussian covariance of station predictors.
    basis : (m, r) np.ndarray
        Correction directions, used separately for each field.
    quadrature_order, continuation_width, penalty, exponential_limit
        Numerical settings of the Gaussian likelihood expectation.
    engine : QuadratureEngine, optional
        Shared evaluator with identical model and numerical settings.

    References
    ----------
    van Niekerk and Rue, Low-rank Variational Bayes correction to the
    Laplace method, JMLR, 2024. https://jmlr.org/papers/v25/21-1405.html
    """

    def __init__(self, centered_model, theta, mode, covariance, basis,
                 quadrature_order=9, continuation_width=.02, penalty=1.,
                 exponential_limit=20., engine=None):
        started = time.perf_counter()
        self.model = centered_model
        self.theta = np.asarray(theta, dtype=float).copy()
        self.mode = np.asarray(mode, dtype=float).copy()
        self.basis = np.asarray(basis, dtype=float)
        self.n = centered_model.n
        if self.theta.shape != (5,) or self.mode.shape != (2 * self.n,):
            raise ValueError('Incorrect hyperparameter or field dimensions')
        if self.basis.ndim != 2 or self.basis.shape[0] != self.n:
            raise ValueError('basis must have one row per mesh vertex')
        if not self.basis.shape[1] or not all(np.isfinite(array).all() for
                array in (self.theta, self.mode, self.basis)):
            raise ValueError('Inputs must be finite with a nonempty basis')

        settings = (quadrature_order, continuation_width, penalty,
                    exponential_limit)
        if engine is None:
            cache = _ENGINE_CACHE.setdefault(centered_model, {})
            if settings not in cache:
                cache[settings] = QuadratureEngine(centered_model, *settings)
            engine = cache[settings]
        actual = (engine.order, engine.width, engine.penalty,
                  engine.exponential_limit)
        if engine.model is not centered_model or actual != settings:
            raise ValueError('The engine uses a different model or settings')

        self.engine = engine
        self.rank = self.basis.shape[1]
        self.dimension = 2 * self.rank
        self.station_basis = np.asarray(centered_model.B @ self.basis)
        precisions = centered_model.precisions(self.theta)[0]
        self.prior_precision = np.zeros((self.dimension, self.dimension))
        self.prior_linear = np.empty(self.dimension)
        for field in range(2):
            block = slice(field * self.rank, (field + 1) * self.rank)
            values = self.mode[field * self.n:(field + 1) * self.n]
            self.prior_precision[block, block] = (
                self.basis.T @ (precisions[field] @ self.basis))
            self.prior_linear[block] = (
                self.basis.T @ (precisions[field] @ values))

        self.prior_precision = (self.prior_precision
                                + self.prior_precision.T) / 2
        self.station_means = centered_model.parameters(self.mode,
                                                       self.theta)[:, :2]
        self.mu_nodes, self.eta_nodes = engine.prepare(self.station_means,
                                                      covariance)
        maximum = centered_model.source.xi_config.xi_max
        self.xi = float(maximum * np.tanh(self.theta[4]))

        self.setup_s = time.perf_counter() - started
        self.result = None
        self.last_coefficients = None
        self.last_value = None
        self.last_gradient = None
        self.last_hessian = None

    def evaluate(self, coefficients, hessian=False):
        """Return surrogate, joint gradient and optional basis Hessian."""
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (self.dimension,) or not np.isfinite(
                coefficients).all():
            raise ValueError('coefficients must have two blocks of basis rank')

        if self.last_coefficients is None or not np.array_equal(
                coefficients, self.last_coefficients):
            shifts = np.column_stack((
                self.station_basis @ coefficients[:self.rank],
                self.station_basis @ coefficients[self.rank:]))
            nll, scores, curvature = self.engine.evaluate(
                self.mu_nodes + shifts[:, 0, None],
                self.eta_nodes + shifts[:, 1, None], self.xi)
            prior_product = self.prior_precision @ coefficients
            value = (nll + self.prior_linear @ coefficients
                     + .5 * coefficients @ prior_product)
            gradient = self.prior_linear + prior_product + np.concatenate([
                self.station_basis.T @ scores[:, field] for field in range(2)])
            H = self.prior_precision.copy()
            for first in range(2):
                rows = slice(first * self.rank, (first + 1) * self.rank)
                for second in range(2):
                    columns = slice(second * self.rank,
                                    (second + 1) * self.rank)
                    H[rows, columns] += self.station_basis.T @ (
                        curvature[:, first, second, None] * self.station_basis)

            if (not np.isfinite(value) or not np.isfinite(gradient).all()
                    or not np.isfinite(H).all()):
                raise FloatingPointError('Nonfinite joint variational terms')

            self.last_coefficients = coefficients.copy()
            self.last_value = float(value)
            self.last_gradient = np.asarray(gradient)
            self.last_hessian = (H + H.T) / 2

        result = self.last_value, self.last_gradient.copy()
        return (*result, self.last_hessian.copy()) if hessian else result

    def fit(self, initial=None, maxiter=80, tolerance=1e-5, progress=False):
        """Minimize the joint coefficient objective using damped Newton steps.

        Parameters
        ----------
        initial : (2 * r,) np.ndarray, optional
            Initial location/log-scale coefficients, zero by default.
        maxiter : int
            Maximum accepted Newton iterations.
        tolerance : float
            Largest absolute coefficient-gradient entry at convergence.
        progress : bool
            Print the accepted iterations and convergence information.
        """
        maxiter = operator.index(maxiter)
        if maxiter < 1 or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Use positive maxiter and tolerance')

        started = time.perf_counter()
        evaluations = self.engine.evaluations
        quadrature_s = self.engine.evaluation_s
        coefficients = (np.zeros(self.dimension) if initial is None
                        else np.asarray(initial, dtype=float).copy())
        value, gradient, H = self.evaluate(coefficients, hessian=True)
        initial_value = value
        initial_gradient = float(np.max(abs(gradient)))
        first_evaluation_s = time.perf_counter() - started
        converged, termination = False, 'iteration_limit'
        damping_steps, backtracks, iterations = 0, 0, 0
        decrement, history = None, []

        for iteration in range(maxiter):
            minimum = float(np.linalg.eigvalsh(H)[0])
            gradient_inf = float(np.max(abs(gradient)))
            if gradient_inf <= tolerance:
                converged = minimum > 0
                termination = ('gradient_tolerance' if converged else
                               'stationary_nonpositive_hessian')
                break

            damping = max(0., 1e-8 - minimum)
            damping_steps += int(damping > 0)
            step = np.linalg.solve(H + damping * np.eye(self.dimension),
                                   gradient)
            slope = float(gradient @ step)
            decrement = slope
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
                                  damping=damping, step_scale=scale,
                                  elapsed_s=time.perf_counter() - started)
                    history.append(record)
                    if progress:
                        print(f'Joint basis VBC {iterations}: '
                              f'objective={value:.10g}, '
                              f'gradient={record["gradient_inf"]:.3g}',
                              flush=True)
                    break

            if not accepted:
                termination = 'line_search_failed'
                break

        gradient_inf = float(np.max(abs(gradient)))
        minimum = float(np.linalg.eigvalsh(H)[0])
        if minimum > 0:
            decrement = float(gradient @ np.linalg.solve(H, gradient))
        if gradient_inf <= tolerance and minimum > 0:
            converged, termination = True, 'gradient_tolerance'
        report = dict(
            converged=converged, termination=termination, rank=self.rank,
            rank_per_field=self.rank, optimization_dimension=self.dimension,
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
            gradient_tolerance=float(tolerance), newton_decrement=decrement,
            temporary_damping_steps=damping_steps, backtracks=backtracks,
            coefficient_norm=float(np.linalg.norm(coefficients)),
            maximum_abs_shift=float(np.max(abs(np.concatenate((
                self.basis @ coefficients[:self.rank],
                self.basis @ coefficients[self.rank:]))))),
            setup_s=self.setup_s, first_evaluation_s=first_evaluation_s,
            quadrature_s=self.engine.evaluation_s - quadrature_s,
            optimization_s=time.perf_counter() - started,
            final_hessian_minimum_eigenvalue=minimum,
            covariance_updated=False, hyperparameters_updated=False,
            mcmc_used_for_fitting=False,
            objective='joint_mean_smooth_surrogate_fixed_covariance',
            history=history)
        self.result = CorrectionResult(coefficients, self.basis,
                                        self.station_basis, report)
        return self.result
