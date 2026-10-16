"""Field/shape LR-SOL and centered PC Matérn hyperparameter updates."""

import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as la

from .config import LRSOLConfig
from .kernel import dual_averaging_step, make_transition
from .reference import (GaussianReference, floor_precision, guarded_optimize,
                        optimize_reference_center, replace_field_reference)
from ._sampling import _BlockedSampler


class CenteredMaternKernel:
    """Exact centered density in log range and log field SD.

    Modal physical fields u = B^-1 w are fixed while hyperparameters move.
    The Gaussian determinant uses every mesh mode. PC log-coordinate
    Jacobians are supplied by PCPrior.logpdf_logs.
    """

    def __init__(self, model):
        self.model = model
        n = model.n_vertices

        def amplitudes(h):
            return jnp.stack((model.spde.amplitudes(h[0], h[1]),
                              model.spde.amplitudes(h[2], h[3])))

        def modal_fields(q):
            return amplitudes(q[model.hyper_slice]) * q[:2 * n].reshape(2, n)

        def logp(h, physical):
            a = amplitudes(h)
            return (-0.5 * jnp.sum((physical / a)**2) - jnp.sum(jnp.log(a))
                    + model.mu_prior.logpdf_logs(h[0], h[1])
                    + model.logsigma_prior.logpdf_logs(h[2], h[3]))

        def back_to_noncentered(q, h, physical):
            z = physical / amplitudes(h)
            return q.at[:2 * n].set(z.ravel()).at[model.hyper_slice].set(h)

        self.modal_fields = jax.jit(modal_fields)
        self.logp = jax.jit(logp)
        self.value_and_grad = jax.jit(jax.value_and_grad(logp))
        self.hessian = jax.jit(jax.hessian(logp))
        self.back_to_noncentered = jax.jit(back_to_noncentered)


def build_blocked_reference(model, centered, config, initial_theta=None):
    """Fit fields, fit centered hyperparameters, then refit at the final h."""
    started = time.perf_counter()
    start = model.initial_theta() if initial_theta is None else initial_theta
    q, field_report = optimize_reference_center(model, start, config)
    if not field_report["optimizer_success"]:
        raise RuntimeError("Initial conditional field fit is not stationary")
    physical = centered.modal_fields(jnp.asarray(q))
    initial_h = q[model.hyper_slice].copy()
    best_h, hyper_report = guarded_optimize(
        lambda h: centered.logp(h, physical),
        lambda h: centered.value_and_grad(h, physical),
        lambda h, v: -np.asarray(centered.hessian(h, physical)) @ v, initial_h,
        config.maxiter, config.gtol)
    if not hyper_report["optimizer_success"]:
        raise RuntimeError("Centered hyperparameter fit is not stationary")
    fitted_hyper_H, fitted_hyper_curvature = floor_precision(
        -np.asarray(centered.hessian(best_h, physical)), config)
    if fitted_hyper_curvature["floored_eigenvalues"]:
        raise RuntimeError("Centered conditional mode has invalid curvature")
    center = np.asarray(centered.back_to_noncentered(q, best_h, physical))
    # Moving h preserves physical fields but changes the conditional mode.
    center, final_report = optimize_reference_center(model, center, config)
    exact_lp = model.validate_theta(center)
    d = model.field_dim
    field_H, field_curvature = floor_precision(
        model.hessian(center)[:d, :d], config)
    final_physical = centered.modal_fields(jnp.asarray(center))
    hyper_H, hyper_curvature = floor_precision(
        -np.asarray(centered.hessian(best_h, final_physical)), config)
    final_hyper_curvature = hyper_curvature.copy()
    curvature_source = "final_physical_fields"
    if hyper_curvature["floored_eigenvalues"]:
        # The field refit changes the centered conditional density. Keep the
        # verified hyperparameter metric rather than flooring a saddle there.
        hyper_H, hyper_curvature = fitted_hyper_H, fitted_hyper_curvature
        curvature_source = "verified_centered_conditional_mode"
    H = la.block_diag(field_H, hyper_H)
    reference = GaussianReference.from_cholesky(center,
                                                la.cholesky(H, lower=True))
    checks = check_blocked_reference(model, reference, H, field_curvature,
                                     hyper_curvature, config)
    report = {
        "reference_type": "blocked_conditional_Laplace",
        "field_optimization": field_report,
        "final_field_optimization": final_report,
        "field_curvature": field_curvature,
        "centered_optimizer_success": hyper_report["optimizer_success"],
        "centered_optimizer_message": hyper_report["optimizer_message"],
        "centered_optimizer_iterations": hyper_report["optimizer_iterations"],
        "centered_gradient_evaluations": hyper_report["gradient_evaluations"],
        "centered_optimization": hyper_report,
        "centered_curvature": hyper_curvature,
        "final_centered_curvature": final_hyper_curvature,
        "centered_curvature_source": curvature_source,
        "final_reference_checks": checks,
        "reference_log_hyperparameters": best_h.tolist(),
        "selected_exact_logposterior": exact_lp,
        "reference_digest": reference.digest,
        "elapsed_s": time.perf_counter() - started
    }
    return reference, report


def check_blocked_reference(model, reference, H, field_curvature,
                            hyper_curvature, config):
    """Reject unsupported, nonstationary, or numerically invalid references."""
    q, d = reference.center, model.field_dim
    gradient = np.asarray(model.gradient(q))[:d]
    whitened = reference.covariance_factor[:d, :d].T @ gradient
    mu, eta, xi = model.predictors(q)
    obs = model.data.station_index
    t = 1 + float(xi) * (model.data.values
                         - np.asarray(mu)[obs]) * np.exp(-np.asarray(eta)[obs])
    L, F = reference.precision_cholesky, reference.covariance_factor
    factor_error = la.norm(H - L @ L.T, np.inf) / la.norm(H, np.inf)
    inverse_error = la.norm(L.T @ F - np.eye(model.dim), np.inf)
    tolerance = max(1e-3, 100 * config.gtol)
    checks = {
        "exact_logposterior": model.validate_theta(q),
        "minimum_t": float(t.min()), "field_gradient_norm": float(
            la.norm(gradient)), "whitened_field_gradient_norm": float(
                la.norm(whitened)), "stationarity_tolerance": tolerance,
        "cholesky_relative_inf_residual": float(factor_error),
        "factor_inverse_inf_residual": float(inverse_error),
        "field_floored_eigenvalues": field_curvature["floored_eigenvalues"],
        "centered_floored_eigenvalues": hyper_curvature["floored_eigenvalues"]
    }
    passed = (np.isfinite(t).all() and t.min() >= 1e-8
              and np.isfinite(whitened).all()
              and la.norm(whitened) <= tolerance
              and field_curvature["floored_eigenvalues"] == 0
              and hyper_curvature["floored_eigenvalues"] == 0
              and factor_error <= 1e-10 and inverse_error <= 1e-6)
    checks["passed"] = bool(passed)
    if not passed:
        raise RuntimeError(f"Blocked reference failed final checks: {checks}")
    return checks


def make_blocked_transition(model, centered, field_config, hyper_config):
    """Compose two exact MH moves; hyperparameters move only when centered."""
    d = model.field_dim

    def one(q, lp, key, angles, center, L, F):
        next_key, field_key, hyper_key = jax.random.split(key, 3)
        h = q[model.hyper_slice]

        def field_target(x):
            return model.logtarget(jnp.concatenate((x, h)))

        def field_gradient(x):
            return model.spatial_gradient(jnp.concatenate((x, h)))

        field_move = make_transition(field_target, field_gradient,
                                     field_config)
        (x, field_lp, _), field_info = field_move(q[:d], lp, field_key,
                                                  angles[0], center[:d],
                                                  L[:d, :d], F[:d, :d])
        field_q = jnp.concatenate((x, h))
        physical = centered.modal_fields(field_q)

        def hyper_target(h):
            return centered.logp(h, physical)

        hyper_move = make_transition(hyper_target, jax.grad(hyper_target),
                                     hyper_config)
        (new_h, _, _), hyper_info = hyper_move(h, hyper_target(h), hyper_key,
                                               angles[1], center[d:],
                                               L[d:, d:], F[d:, d:])
        candidate = centered.back_to_noncentered(field_q, new_h, physical)
        candidate_lp = model.logtarget(candidate)
        valid = jnp.isfinite(candidate_lp) & jnp.all(jnp.isfinite(candidate))
        accepted = hyper_info[0] & valid
        hyper_info = (accepted, jnp.where(valid, hyper_info[1], 0.0),
                      hyper_info[2], hyper_info[3] | ~valid)
        final_q = jnp.where(accepted, candidate, field_q)
        final_lp = jnp.where(accepted, candidate_lp, field_lp)
        info = tuple(jnp.stack((a, b)) for a, b in zip(field_info, hyper_info))
        return (final_q, final_lp, next_key), info

    return one


def make_blocked_runner(model, centered, field_config, hyper_config, length,
                        shared_angles=False):
    transition = make_blocked_transition(model, centered, field_config,
                                         hyper_config)
    batched = jax.vmap(transition, in_axes=(0, 0, 0, 0, None, None, None))

    @jax.jit
    def run(q, lp, keys, angles, dual, center, L, F, adapt):

        def body(carry, _):
            q, lp, keys, angle, da = carry
            (q, lp, keys), info = batched(q, lp, keys, angle, center, L, F)
            if shared_angles:
                field_da, field_angle = dual_averaging_step(
                    da[:1, 0], info[1][:, 0].mean(keepdims=True), field_config)
                hyper_da, hyper_angle = dual_averaging_step(
                    da[:1, 1], info[1][:, 1].mean(keepdims=True), hyper_config)
                field_da = jnp.broadcast_to(field_da, da[:, 0].shape)
                hyper_da = jnp.broadcast_to(hyper_da, da[:, 1].shape)
                field_angle = jnp.broadcast_to(field_angle, angle[:, 0].shape)
                hyper_angle = jnp.broadcast_to(hyper_angle, angle[:, 1].shape)
            else:
                field_da, field_angle = dual_averaging_step(
                    da[:, 0], info[1][:, 0], field_config)
                hyper_da, hyper_angle = dual_averaging_step(
                    da[:, 1], info[1][:, 1], hyper_config)
            new_da = jnp.stack((field_da, hyper_da), axis=1)
            new_angle = jnp.stack((field_angle, hyper_angle), axis=1)
            da = jnp.where(adapt, new_da, da)
            angle = jnp.where(adapt, new_angle, angle)
            return (q, lp, keys, angle, da), (q, lp, *info)

        return jax.lax.scan(body, (q, lp, keys, angles, dual), xs=None,
                            length=length)

    return run


class BlockedASISMCMC(_BlockedSampler):
    """Median-reference field moves and centered Matérn hyperparameter moves.

    At each warmup reference update, fix h at the pooled median log ranges
    and log field SDs, and fit the conditional field/shape mode and Hessian.
    Preserve the existing centered-hyperparameter reference update rule.
    The independent block centers and shared angles freeze before retained
    sampling. Both blocks use exact MH correction; tau is field SD.

    References
    ----------
    Yu and Meng, An Ancillarity-Sufficiency Interweaving Strategy for
    Boosting MCMC Efficiency, J. Comput. Graph. Statist., 2011.
    https://doi.org/10.1198/jcgs.2011.203main
    """

    sampler_name = "blocked_asis_median_fields"
    block_names = ("field_shape", "centered_hyperparameters")

    def __init__(self, model, *, lrsol=None, centered=None, adaptation=None,
                 laplace=None, reference=None, shared_angles=True):
        if not isinstance(shared_angles, bool):
            raise ValueError("shared_angles must be a boolean")
        if shared_angles and lrsol is None:
            lrsol = LRSOLConfig(angle_jitter=0.0)
        super().__init__(model, lrsol=lrsol, adaptation=adaptation,
                         laplace=laplace, reference=reference)
        self.centered_config = centered or LRSOLConfig(
            steps=8, total_angle=0.3, angle_jitter=0.0)
        self.shared_angles = shared_angles
        if shared_angles and (self.config.angle_jitter
                              or self.centered_config.angle_jitter):
            raise ValueError("Shared angles need angle_jitter=0 "
                             "in both blocks")
        self.centered = CenteredMaternKernel(model)
        self.field_conditioning_log_h = None
        if reference is not None:
            d = model.field_dim
            if np.any(reference.precision_cholesky[d:, :d] != 0):
                raise ValueError("Blocked reference needs zero cross blocks")
            self.field_conditioning_log_h = reference.center[d:].copy()

    def kernel_configuration(self):
        settings = {
            "sampler": self.sampler_name, "field": self.config.to_dict(),
            "centered": self.centered_config.to_dict(),
            "spatial_gradient": "explicit_gev_spde_v1",
            "field_reference_update": "fixed_pooled_median_log_h_v1"
        }
        if self.shared_angles:
            settings["shared_angles"] = True
        return settings

    def _build_reference(self, initial_theta):
        reference, report = build_blocked_reference(
            self.model, self.centered, self.laplace, initial_theta)
        self.field_conditioning_log_h = reference.center[
            self.model.hyper_slice].copy()
        return reference, report

    def _rebuild_centered_reference(self, pooled, reference, iteration):
        started = time.perf_counter()
        report = {
            "iteration": int(iteration), "pooled_states": len(pooled),
            "pool_includes_rejections": True, "chain_states_changed": False,
            "previous_reference_digest": reference.digest
        }
        try:
            h = np.asarray(pooled)[:, self.model.hyper_slice]
            median = np.median(h, axis=0)
            mad = np.maximum(np.median(abs(h - median), axis=0), 0.1)
            nearest = int(np.argmin(np.mean(((h - median) / mad)**2, axis=1)))
            start = self.model.replace_hyperparameters(pooled[nearest], median,
                                                       preserve_fields=True)
            new, details = self._build_reference(start)
            report.update(details, success=True, selected_pool_index=nearest)
        except (ValueError, RuntimeError, FloatingPointError,
                np.linalg.LinAlgError) as error:
            new = reference
            report.update(success=False, error=str(error),
                          reference_digest=reference.digest)
            warnings.warn(f"Blocked reference rebuild failed: {error}",
                          RuntimeWarning)
        report["elapsed_s"] = time.perf_counter() - started
        return new, report

    def _rebuild_reference(self, pooled, reference, iteration):
        started = time.perf_counter()
        previous_conditioning = self.field_conditioning_log_h
        legacy, legacy_report = self._rebuild_centered_reference(
            pooled, reference, iteration)
        h = np.asarray(pooled)[:, self.model.hyper_slice]
        median = np.median(h, axis=0)
        mad = np.maximum(np.median(abs(h - median), axis=0), .1)
        nearest = int(np.argmin(np.mean(((h - median) / mad)**2, axis=1)))
        updated, field_report = replace_field_reference(
            self.model, legacy, pooled[nearest], median, self.laplace)
        self.field_conditioning_log_h = median.copy()
        report = dict(
            iteration=int(iteration), pooled_states=len(pooled),
            pool_includes_rejections=True, chain_states_changed=False,
            previous_reference_digest=reference.digest,
            reference_digest=updated.digest, success=True,
            reference_type='median_h_field_legacy_centered_Laplace',
            selected_pool_index=nearest,
            field_reference=field_report, legacy_update=legacy_report,
            legacy_update_success=legacy_report['success'],
            centered_geometry_preserved=field_report[
                'centered_geometry_preserved'],
            elapsed_s=time.perf_counter() - started)
        if previous_conditioning is not None:
            report['previous_field_conditioning_log_h'] = np.asarray(
                previous_conditioning).tolist()
        print(f'Field reference fixed at pooled median h={np.exp(median)}; '
              'centered reference preserved.', flush=True)
        return updated, report

    def _reference_metadata(self, reference):
        return dict(
            field_reference_update='fixed_pooled_median_log_h_v1',
            field_conditioning_log_h=None
            if self.field_conditioning_log_h is None
            else self.field_conditioning_log_h.tolist(),
            block_centers_are_independent=True,
            centered_reference_update='unchanged_legacy_conditional_Laplace')

    def _load_resume(self, path, chains):
        state, reference, metadata = super()._load_resume(path, chains)
        values = metadata.get('field_conditioning_log_h')
        self.field_conditioning_log_h = (
            None if values is None else np.asarray(values))
        return state, reference, metadata

    def _chunk_runner(self, length):
        return make_blocked_runner(self.model, self.centered, self.config,
                                   self.centered_config, length,
                                   shared_angles=self.shared_angles)

    def _initial_angles(self, chains):
        angles = jnp.array(
            [self.config.total_angle, self.centered_config.total_angle])
        return jnp.broadcast_to(angles, (chains, 2))

    def _stat_shape(self, chains, samples):
        return (chains, samples, 2)

    def _gradient_counts(self, samples, chains, iteration):
        field = self.config.steps + 1
        centered = self.centered_config.steps + 1
        cost = field + centered
        return {
            "per_transition": cost, "field_per_transition": field,
            "centered_per_transition": centered,
            "retained_per_chain": samples * cost,
            "warmup_per_chain_this_segment": iteration * cost,
            "retained_total_all_chains": chains * samples * cost,
            "warmup_total_all_chains_this_segment": chains * iteration * cost,
            "reference_work": "Separate counts in reference reports"
        }
