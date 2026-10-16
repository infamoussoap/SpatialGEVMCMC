"""Nested Laplace marginal inference and the joint Normal approximation."""
import math
import time
import jax.numpy as jnp
import numpy as np
import scipy.linalg as la
import scipy.optimize as opt
import scipy.sparse as ss

from .model import CenteredGEV
from .sparse import SparseFactor


class LaplaceGEV:
    """SpatialGEV's Laplace-MQ method with exact sparse implicit gradients.

    Conditional nodal modes and their positive Hessians define the Laplace
    marginal posterior of four log Matérn parameters and common shape zeta.
    JAX supplies likelihood derivatives through order three. Sparse LDL
    solves and selected inverse entries supply mode sensitivities and exact
    log-determinant gradients, without stochastic trace estimates.
    Marginal curvature uses checked central differences of these gradients.

    References
    ----------
    Chen, Ramezan, and Lysy, Fast and Scalable Inference for Spatial Extreme
    Value Models, 2024. https://doi.org/10.1002/cjs.11829
    """

    def __init__(self, model, field_tolerance=2e-6, field_maxiter=100,
                 marginal_tolerance=3e-4, marginal_maxiter=150,
                 curvature_step=1e-3):
        self.model = CenteredGEV(model)
        self.field_tolerance = field_tolerance
        self.field_maxiter = field_maxiter
        self.marginal_tolerance = marginal_tolerance
        self.marginal_maxiter = marginal_maxiter
        self.curvature_step = curvature_step

        self._initial_w, self._initial_theta = self.model.initial_state()
        self._last = None
        self.evaluations = 0
        self.field_iterations = 0
        self.temporary_damping_steps = 0
        self.history = []
        self.result = None

    def _supported_start(self, theta, start):
        if np.isfinite(start).all() and self.model.support_minimum(
                start, theta) > 1e-7:
            return np.array(start, copy=True)
        source = self.model.source
        y = source.data.values
        mu = float(np.median(y))
        xi = source.xi_config.xi_max * np.tanh(theta[4])
        scale = max(float(np.std(y)), 2 * abs(xi) * np.max(abs(y - mu)), 1e-3)
        offsets = source.intercepts
        return np.r_[np.full(self.model.n, mu - offsets[0]),
                     np.full(self.model.n, np.log(scale) - offsets[1])]

    def conditional_mode(self, theta, start=None, prepared=None):
        """Safeguarded Newton fit; damping is confined to search directions."""
        Q, _, _ = (self.model.precisions(theta) if prepared is None
                   else prepared)
        start = self._initial_w if start is None else start
        w = self._supported_start(theta, start)
        damped = 0
        for iteration in range(self.field_maxiter):
            value, gradient, H, params = self.model.conditional_terms(w, theta,
                                                                    Q)
            if not np.isfinite(value) or not np.isfinite(gradient).all():
                raise RuntimeError('Conditional optimization left GEV support')
            factor, damping = None, 0.0
            metric = np.maximum(abs(H.diagonal()), 1e-10)
            for attempt in range(16):
                try:
                    trial = H if damping == 0 else H + ss.diags(damping*metric)
                    factor = SparseFactor(trial)
                    direction = -factor.solve(gradient)
                    break
                except np.linalg.LinAlgError:
                    damping = 1e-6 if damping == 0 else 10 * damping
            if factor is None:
                raise RuntimeError('Cannot obtain a conditional Newton step')
            decrement = float(np.sqrt(max(0, -gradient @ direction)))
            if damping == 0 and decrement <= self.field_tolerance:
                report = dict(iterations=iteration, newton_decrement=decrement,
                              gradient_inf=float(np.max(abs(gradient))),
                              minimum_support=self.model.support_minimum(
                                  w, theta), temporary_damping_steps=damped,
                              factor_relative_error=factor.factor_error,
                              final_regularization=0.0)
                self.field_iterations += iteration
                self.temporary_damping_steps += damped
                return w, value, factor, params, report
            damped += int(damping > 0)
            slope = float(gradient @ direction)
            alpha = 1.0
            accepted = False
            for _ in range(35):
                candidate = w + alpha * direction
                candidate_value = self.model.conditional_terms(
                    candidate, theta, Q, curvature=False)[0]
                rounding = 2e-10 * max(1.0, abs(value))
                if (np.isfinite(candidate_value)
                        and candidate_value <= value + 1e-4 * alpha * slope
                        + rounding):
                    w, accepted = candidate, True
                    break
                alpha *= 0.5
            if not accepted:
                raise RuntimeError('Conditional Newton line search failed')
        raise RuntimeError('Conditional mode did not reach stationarity')

    def evaluate(self, theta, start=None):
        """Marginal negative log posterior and its total implicit gradient."""
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (5,) or not np.isfinite(theta).all():
            raise ValueError('theta needs five finite values')
        if (self._last is not None
                and np.array_equal(theta, self._last['theta'])):
            return self._last
        prepared = self.model.precisions(theta)
        Q, derivatives, prior_factors = prepared
        if start is None and self._last is not None:
            start = self._last['w']
        w, conditional, factor, params, report = self.conditional_mode(
            theta, start, prepared)
        n = self.model.n
        local = np.asarray(self.model.station_hessian(params))
        scores = np.asarray(self.model.station_gradient(params))
        cross = np.zeros((2 * n, 5))
        partial = np.zeros(5)
        for j, derivative in enumerate(derivatives):
            i = j // 2
            block = slice(i * n, (i + 1) * n)
            cross[block, j] = derivative @ w[block]
            partial[j] = (0.5 * w[block] @ cross[block, j]
                          - 0.5 * prior_factors[i].trace_product(derivative))
        cross[:, 4] = np.r_[self.model.B.T @ local[:, 0, 2],
                            self.model.B.T @ local[:, 1, 2]]
        partial[4] = scores[:, 2].sum()
        prior, prior_gradient = self.model.prior_value_grad(theta)
        partial += np.asarray(prior_gradient)
        sensitivity = -factor.solve(cross)
        station_sensitivity = np.stack(
            [self.model.B @ sensitivity[:n],
             self.model.B @ sensitivity[n:]], axis=1)
        directions = np.zeros((5, len(params), 3))
        directions[:, :, :2] = station_sensitivity.transpose(2, 0, 1)
        directions[4, :, 2] = 1.0
        local_derivatives = np.asarray(self.model.hessian_directions(
            jnp.asarray(params), jnp.asarray(directions)))[:, :, :2, :2]
        projected = self.model.projected_covariance(factor)
        gradient = partial + 0.5 * np.einsum('sij,ksij->k', projected,
                                             local_derivatives)
        for j, derivative in enumerate(derivatives):
            coo = derivative.tocoo()
            offset = (j // 2) * n
            entries = factor.entries(coo.col + offset, coo.row + offset)
            gradient[j] += 0.5 * np.dot(entries, coo.data)
        value = (conditional - 0.5 * sum(f.logdet for f in prior_factors)
                 + float(prior) + 0.5 * factor.logdet)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise RuntimeError('Nonfinite Laplace marginal posterior')
        self.evaluations += 1
        self.history.append(dict(evaluation=self.evaluations,
                                 theta=theta.tolist(), negative_logposterior=
                                 float(value), gradient=gradient.tolist(),
                                 conditional=report))
        self._last = dict(theta=theta.copy(), w=w, value=float(value),
                          gradient=gradient, factor=factor,
                          sensitivity=sensitivity, conditional_report=report)
        return self._last

    def curvature(self, theta, step):
        columns = []
        for j in range(5):
            direction = np.zeros(5)
            direction[j] = step
            plus = self.evaluate(theta + direction)['gradient'].copy()
            minus = self.evaluate(theta - direction)['gradient'].copy()
            columns.append((plus - minus) / (2 * step))
        raw = np.column_stack(columns)
        asymmetry = la.norm(raw - raw.T) / max(la.norm(raw), 1e-30)
        return (raw + raw.T) * 0.5, float(asymmetry)

    def fit(self, initial_theta=None, progress=True):
        """Fit the marginal mode and checked joint Gaussian moments.

        Parameters
        ----------
        initial_theta : (5,) np.ndarray, optional
            Four log range/SD coordinates followed by zeta. The default
            uses the PC prior medians and the model's initial shape.
        progress : bool
            Print accepted marginal iterations and curvature checks.

        Returns
        -------
        result : LaplaceResult
            Centered joint Gaussian approximation and validation report.
        """
        started = time.perf_counter()
        initial = (self._initial_theta if initial_theta is None
                   else np.asarray(initial_theta, dtype=float))
        scale = np.array([0.2, 0.1, 0.2, 0.1, 0.03])
        callback_iterations = 0

        def objective(x):
            record = self.evaluate(initial + scale * x)
            return record['value'], record['gradient'] * scale

        def callback(x):
            nonlocal callback_iterations
            callback_iterations += 1
            if progress:
                record = self.evaluate(initial + scale * x)
                print(f'Marginal iteration {callback_iterations}: '
                      f'nlp={record["value"]:.6f}, '
                      f'|gradient|={la.norm(record["gradient"]):.3g}, '
                      f'theta={record["theta"]}', flush=True)

        result = opt.minimize(objective, np.zeros(5), jac=True, method='BFGS',
                              callback=callback, options={
                                  'gtol': (self.marginal_tolerance
                                           * scale.min()),
                                  'maxiter': self.marginal_maxiter})
        theta = initial + scale * result.x
        record = self.evaluate(theta)
        gradient_norm = float(la.norm(record['gradient']))
        if gradient_norm > max(2e-3, 5 * self.marginal_tolerance):
            raise RuntimeError(f'Marginal mode is not stationary: '
                               f'{result.message}; gradient={gradient_norm}')
        optimization_s = time.perf_counter() - started
        if progress:
            print('Checking marginal curvature at two difference steps...',
                  flush=True)
        H, asymmetry = self.curvature(theta, self.curvature_step)
        fine_H, fine_asymmetry = self.curvature(theta, self.curvature_step / 2)
        convergence = la.norm(fine_H - H) / max(la.norm(fine_H), 1e-30)
        if convergence > 2e-3 or fine_asymmetry > 2e-3:
            raise RuntimeError('Marginal curvature did not pass step checks')
        L = la.cholesky(fine_H, lower=True)
        covariance = la.cho_solve((L, True), np.eye(5))
        record = self.evaluate(theta)
        eigenvalues = la.eigvalsh(fine_H)
        report = dict(
            method='Laplace marginal plus joint Gaussian (SpatialGEV MQ)',
            optimization_s=optimization_s, fit_s=time.perf_counter() - started,
            marginal_optimizer_success=bool(result.success),
            marginal_optimizer_message=str(result.message),
            marginal_iterations=int(result.nit), marginal_evaluations=
            self.evaluations, field_iterations=self.field_iterations,
            marginal_gradient_norm=gradient_norm,
            marginal_negative_logposterior=record['value'],
            marginal_precision_eigenvalues=eigenvalues.tolist(),
            curvature_step=self.curvature_step,
            curvature_relative_step_difference=float(convergence),
            curvature_relative_asymmetry=asymmetry,
            fine_curvature_relative_asymmetry=fine_asymmetry,
            temporary_damping_steps=self.temporary_damping_steps,
            final_regularization=0.0,
            conditional=record['conditional_report'],
            sparse_backend='SuperLU symmetric LDL with positive-pivot checks',
            trace_method='exact Takahashi selected inverse',
            model_fingerprint=self.model.source.fingerprint)
        self.result = LaplaceResult(self.model, record['w'], theta,
                                     record['factor'], covariance,
                                     record['sensitivity'], report)
        return self.result


class LaplaceResult:
    """Joint Normal approximation in nodal fields and five parameters."""

    def __init__(self, model, field_mean, theta_mean, field_factor,
                 theta_covariance, sensitivity, report):
        self.model = model
        self.field_mean = field_mean
        self.theta_mean = theta_mean
        self.field_factor = field_factor
        self.theta_covariance = theta_covariance
        self.sensitivity = sensitivity
        self.report = report
        self.theta_factor = la.cholesky(theta_covariance, lower=True)

    def field_variance(self):
        """Return (2*M,) variances, ordered location then log-scale field."""
        ids = np.arange(len(self.field_mean))
        conditional = self.field_factor.entries(ids, ids)
        return conditional + np.einsum('ij,jk,ik->i', self.sensitivity,
                                        self.theta_covariance,
                                        self.sensitivity)

    def station_covariance(self):
        """Return (N, 2, 2) covariance of station location and log scale."""
        conditional = self.model.projected_covariance(self.field_factor)
        n = self.model.n
        J = np.stack((self.model.B @ self.sensitivity[:n],
                      self.model.B @ self.sensitivity[n:]), axis=1)
        return conditional + np.einsum('sij,jk,slk->sil', J,
                                        self.theta_covariance, J)

    def draw(self, draws=25000, seed=12345, batch_size=250):
        """Yield untruncated joint Gaussian draws in bounded-memory batches.

        Returns
        -------
        batches : iterator of (fields, theta)
            fields has shape (batch, 2*M); theta has shape (batch, 5).
            No GEV support filtering is applied to the Gaussian approximation.
        """
        rng = np.random.default_rng(seed)
        for first in range(0, draws, batch_size):
            count = min(batch_size, draws - first)
            delta = rng.normal(size=(count, 5)) @ self.theta_factor.T
            noise = self.field_factor.sample(rng, count)
            fields = self.field_mean + delta @ self.sensitivity.T + noise
            yield fields, self.theta_mean + delta
