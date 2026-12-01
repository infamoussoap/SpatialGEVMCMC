"""Optional tuning settings; range is rho and continuum field SD is tau."""
import math


class _Immutable:
    """Keep settings and reference records stable after validation."""

    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError(f"{type(self).__name__} is immutable")
        object.__setattr__(self, name, value)

    def to_dict(self):
        return {name: value for name, value in vars(self).items()
                if name != "_sealed"}


def positive(name, value):
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a finite positive number")


def integer(name, value, minimum=0):
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")


class NormalPrior(_Immutable):
    """Normal prior for a sampled location or log-scale intercept."""

    def __init__(self, mean, sd):
        if not math.isfinite(mean):
            raise ValueError("Normal prior mean must be finite")
        positive("Normal prior sd", sd)

        self.mean = mean
        self.sd = sd
        self._sealed = True


class XiConfig(_Immutable):
    """Common shape xi = xi_max * tanh(zeta), or a fixed xi.

    The Normal prior is on zeta. The default bounds xi to (-0.5, 0.5).
    """

    def __init__(self, xi_max=0.5, zeta_prior_mean=0.0, zeta_prior_sd=0.65,
                 fixed_xi=None):
        positive("xi_max", xi_max)
        positive("zeta_prior_sd", zeta_prior_sd)
        if not math.isfinite(zeta_prior_mean):
            raise ValueError("zeta_prior_mean must be finite")
        if (fixed_xi is not None
                and (not math.isfinite(fixed_xi) or abs(fixed_xi) >= xi_max)):
            raise ValueError("fixed_xi must be finite with abs(xi) < xi_max")

        self.xi_max = xi_max
        self.zeta_prior_mean = zeta_prior_mean
        self.zeta_prior_sd = zeta_prior_sd
        self.fixed_xi = fixed_xi
        self._sealed = True


class LRSOLConfig(_Immutable):
    """Rotation count and angle tuning for a full-refresh block."""

    def __init__(self, steps=8, total_angle=1.0, target_accept=0.8,
                 min_total_angle=1e-4, max_total_angle=2 * math.pi / 3,
                 angle_jitter=0.0):
        integer("steps", steps, 1)
        for name in ("total_angle", "min_total_angle", "max_total_angle"):
            positive(name, locals()[name])
        if not min_total_angle <= total_angle <= max_total_angle:
            raise ValueError("Require min angle <= total angle <= max angle")
        if not 0 < target_accept < 1:
            raise ValueError("target_accept must be in (0, 1)")
        if not 0 <= angle_jitter < 1:
            raise ValueError("angle_jitter must be in [0, 1)")

        self.steps = steps
        self.total_angle = total_angle
        self.target_accept = target_accept
        self.min_total_angle = min_total_angle
        self.max_total_angle = max_total_angle
        self.angle_jitter = angle_jitter
        self._sealed = True


class LaplaceConfig(_Immutable):
    """Guarded optimization and curvature settings for initialization."""

    def __init__(self, maxiter=1500, refresh_maxiter=1500, gtol=1e-5,
                 eig_floor=1e-5, relative_eig_floor=1e-10,
                 initial_jitter=0.05):
        integer("maxiter", maxiter, 1)
        integer("refresh_maxiter", refresh_maxiter, 1)
        for name in ("gtol", "eig_floor", "relative_eig_floor",
                     "initial_jitter"):
            positive(name, locals()[name])

        self.maxiter = maxiter
        self.refresh_maxiter = refresh_maxiter
        self.gtol = gtol
        self.eig_floor = eig_floor
        self.relative_eig_floor = relative_eig_floor
        self.initial_jitter = initial_jitter
        self._sealed = True


class FiniteAdaptationConfig(_Immutable):
    """Gaussian reference windows, final angle tuning, then fixed settling.

    Only discarded warmup adapts the proposals. The mesh and model stay fixed.
    """

    def __init__(self, windows=2, window_size=1000, tune=500, settle=500,
                 pool_fraction=0.5):
        for name in ("windows", "tune", "settle"):
            integer(name, locals()[name])
        integer("window_size", window_size, 1)
        if not 0 < pool_fraction <= 1:
            raise ValueError("pool_fraction must be in (0, 1]")

        self.windows = windows
        self.window_size = window_size
        self.tune = tune
        self.settle = settle
        self.pool_fraction = pool_fraction
        self._sealed = True

    @property
    def warmup(self):
        return self.windows * self.window_size + self.tune + self.settle
