"""Laplace initialization and finite Gaussian proposal-reference rebuilding.

The reference is NEVER substituted for the posterior in an acceptance ratio.
"""
import hashlib
import time
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as la
import scipy.optimize as opt
from .config import _Immutable


def floor_precision(raw, config):
    raw = (np.asarray(raw) + np.asarray(raw).T) * 0.5
    eig, U = la.eigh(raw, check_finite=True)
    floor = max(config.eig_floor,
                config.relative_eig_floor * float(np.max(abs(eig))))
    clipped = np.maximum(eig, floor)
    H = (U * clipped) @ U.T
    H = (H + H.T) * 0.5
    return H, {
        "raw_min_eigenvalue": float(eig.min()), "raw_max_eigenvalue": float(
            eig.max()), "precision_eigenvalue_floor": float(floor),
        "floored_eigenvalues": int(np.sum(eig < floor))
    }


class GaussianReference(_Immutable):
    """Validated Gaussian whitening maps for conditional LR-SOL blocks."""

    def __init__(self, center, precision_cholesky, covariance_factor):
        self.center = center
        self.precision_cholesky = precision_cholesky
        self.covariance_factor = covariance_factor

        m = np.array(self.center, dtype=float, copy=True)
        L = np.array(self.precision_cholesky, dtype=float, copy=True)
        F = np.array(self.covariance_factor, dtype=float, copy=True)
        if m.ndim != 1 or L.shape != (len(m), len(m)) or F.shape != L.shape:
            raise ValueError("Inconsistent Gaussian reference dimensions")
        if not all(np.isfinite(x).all() for x in (m, L, F)):
            raise ValueError("Gaussian reference must be finite")
        if np.any(np.diag(L) <= 0) or not np.allclose(L, np.tril(L),
                                                      atol=1e-12, rtol=0):
            raise ValueError(
                "precision_cholesky needs a positive lower triangular factor"
            )
        # Inconsistent factors would invalidate the LR-SOL map.
        if not np.allclose(L.T @ F, np.eye(len(m)), atol=2e-7, rtol=2e-7):
            raise ValueError(
                "Inconsistent reference factors; excessive conditioning"
            )
        for name, value in (("center", m), ("precision_cholesky", L),
                            ("covariance_factor", F)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

        self._sealed = True

    @classmethod
    def from_cholesky(cls, center, L):
        F = la.solve_triangular(
            np.asarray(L).T, np.eye(len(center)), lower=False)
        return cls(center, L, F)

    @property
    def digest(self):
        h = hashlib.sha256()
        for a in (self.center, self.precision_cholesky,
                  self.covariance_factor):
            h.update(a.tobytes())
        return h.hexdigest()

    @property
    def covariance(self):
        return self.covariance_factor @ self.covariance_factor.T


def guarded_optimize(logtarget, value_and_grad, hessian_product, start,
                     maxiter, gtol):
    """Fit an exact-support mode, checking gradients after solver termination.

    L-BFGS-B provides a fast first attempt. A false convergence flag or large
    remaining gradient triggers trust-region refinement using exact HVPs.
    Objective scaling changes numerical units, not the optimizing point.
    """
    started = time.perf_counter()
    best = np.asarray(start, dtype=float).copy()
    best_lp = float(logtarget(best))
    gradient = np.asarray(value_and_grad(best)[1], dtype=float)
    best_norm = float(la.norm(gradient))
    if not np.isfinite(best_lp) or not np.isfinite(gradient).all():
        raise ValueError("Optimization needs a finite supported start")
    count, invalid, products = 1, 0, 0
    scale = 1000.0
    tolerance = max(1e-3, 100 * gtol)
    attempts = []

    def objective(x):
        nonlocal best, best_lp, best_norm, count, invalid
        exact = float(logtarget(x))
        gradient = np.asarray(value_and_grad(x)[1], dtype=float)
        count += 1
        if not np.isfinite(exact) or not np.isfinite(gradient).all():
            invalid += 1
            return np.inf, np.zeros_like(x)
        norm = float(la.norm(gradient))
        if exact > best_lp or (exact == best_lp and norm < best_norm):
            best, best_lp, best_norm = np.array(x), exact, norm
        return -exact / scale, -gradient / scale

    def hessp(x, v):
        nonlocal products
        products += 1
        return np.asarray(hessian_product(x, v)) / scale

    for method in ("L-BFGS-B", "trust-krylov"):
        options = {"maxiter": maxiter, "gtol": gtol / scale}
        kwargs = {}
        if method == "L-BFGS-B":
            options.update(ftol=1e-14, maxls=50, maxcor=30)
        else:
            kwargs["hessp"] = hessp
        result = opt.minimize(objective, best, jac=True, method=method,
                              options=options, **kwargs)
        objective(result.x)
        attempts.append({
            "method": method, "scipy_success": bool(result.success),
            "message": str(result.message), "iterations": int(result.nit),
            "selected_gradient_norm": best_norm
        })
        if best_norm <= tolerance:
            break

    report = {
        "optimizer_success": best_norm <= tolerance, "optimizer_message": str(
            result.message), "optimizer_iterations": sum(
                a["iterations"]
                for a in attempts), "optimizer_attempts": attempts,
        "gradient_evaluations": count, "exact_objective_evaluations": count,
        "nonfinite_optimizer_evaluations": invalid,
        "hessian_vector_products": products,
        "selected_exact_logposterior": best_lp,
        "selected_gradient_norm": best_norm,
        "stationarity_tolerance": tolerance, "objective_scale": scale,
        "optimizer_s": time.perf_counter() - started,
        "certified_global_mode": False
    }
    return best, report


def optimize_reference_center(model, start, config):
    """Optimize fields at fixed hyperparameters with safeguarded fits.

    Conditional optimization fixes hyperparameters only while constructing
    a proposal reference. It does not fix them in the MCMC state.
    """
    start = np.asarray(start, dtype=float).copy()
    model.validate_theta(start)
    width = model.field_dim
    tail = jnp.asarray(start[width:])

    def expand(x):
        return jnp.concatenate((jnp.asarray(x), tail))

    def value_and_grad(x):
        value, gradient = model.value_and_grad(expand(x))
        return value, gradient[:width]

    @jax.jit
    def hessian_product(x, v):
        q = expand(x)
        direction = jnp.concatenate((v, jnp.zeros_like(tail)))
        return -jax.jvp(model.gradient, (q, ), (direction, ))[1][:width]

    limit = config.refresh_maxiter
    best, report = guarded_optimize(lambda x: model.logtarget(expand(x)),
                                    value_and_grad, hessian_product,
                                    start[:width], limit, config.gtol)
    report["mode_type"] = "conditional_noncentered"
    return np.r_[best, start[width:]], report


def hyper_digest(reference, field_dim):
    digest = hashlib.sha256()
    for array in (reference.center[field_dim:],
                  reference.precision_cholesky[field_dim:, field_dim:],
                  reference.covariance_factor[field_dim:, field_dim:]):
        digest.update(array.tobytes())
    return digest.hexdigest()


def replace_field_reference(model, reference, start, log_h, config):
    """Fit the existing field/shape block with four hyperparameters fixed.

    Parameters
    ----------
    model : SpatialGEV
        Exact Experiment A posterior target.
    reference : GaussianReference
        Legacy update; its centered-hyperparameter block is preserved.
    start : (model.dim,) np.ndarray
        Supported optimization start in noncentered coordinates.
    log_h : (4,) np.ndarray
        Pooled warmup-median log ranges and log field standard deviations.
    config : LaplaceConfig
        Conditional optimization settings.

    Returns
    -------
    updated : GaussianReference
        New field/shape center and factors, original hyperparameter block.
    report : dict
        Conditioning values, convergence and exact block-preservation checks.
    """
    started = time.perf_counter()
    d = model.field_dim
    start = model.replace_hyperparameters(start, log_h, preserve_fields=True)
    mode, optimization = optimize_reference_center(model, start, config)
    if not optimization['optimizer_success']:
        raise RuntimeError('Median-h conditional field fit did not converge')
    if not np.array_equal(mode[d:], log_h):
        raise RuntimeError('Conditional fitting changed the fixed median h')
    H = model.hessian(mode)[:d, :d]
    field_L = la.cholesky(H, lower=True)
    field_F = la.solve_triangular(field_L.T, np.eye(d), lower=False)
    gradient = np.asarray(model.gradient(mode))[:d]
    whitened_norm = float(la.norm(field_F.T @ gradient))
    residual = float(la.norm(H - field_L @ field_L.T, np.inf)
                     / la.norm(H, np.inf))
    if whitened_norm > max(1e-3, 100 * config.gtol) or residual > 1e-10:
        raise RuntimeError('Median-h field reference failed numerical checks')
    center = reference.center.copy()
    L = reference.precision_cholesky.copy()
    F = reference.covariance_factor.copy()
    center[:d], L[:d, :d], F[:d, :d] = mode[:d], field_L, field_F
    updated = GaussianReference(center, L, F)
    preserved = hyper_digest(updated, d) == hyper_digest(reference, d)
    if not preserved:
        raise RuntimeError('The centered-hyperparameter geometry changed')
    report = dict(
        conditioning_log_hyperparameters=np.asarray(log_h).tolist(),
        conditioning_hyperparameters=np.exp(log_h).tolist(),
        conditioning_values_fixed=True, optimization=optimization,
        field_gradient_norm=float(la.norm(gradient)),
        whitened_field_gradient_norm=whitened_norm,
        factorization_relative_residual=residual,
        eigenvalue_flooring=False, centered_geometry_preserved=preserved,
        centered_geometry_digest=hyper_digest(updated, d),
        exact_support_valid=bool(model.support_valid(mode)),
        elapsed_s=time.perf_counter() - started)
    return updated, report
