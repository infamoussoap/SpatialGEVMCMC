"""Weighted numerical summaries for nested Gaussian mixtures."""
import operator

import numpy as np
from scipy.special import logsumexp


def normalize_log_weights(log_weights):
    """Normalize raw log weights without smoothing or truncation.

    Parameters
    ----------
    log_weights : (K,) np.ndarray
        Log importance weights. Negative infinity denotes zero mass.

    Returns
    -------
    weights : (K,) np.ndarray
        Nonnegative weights summing to one.
    """
    values = np.asarray(log_weights, dtype=float)
    if values.ndim != 1 or not values.size:
        raise ValueError("log_weights must be a nonempty vector")

    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("log_weights cannot contain NaN or positive infinity")
    if not np.isfinite(values).any():
        raise ValueError("At least one log weight must be finite")

    weights = np.exp(values - logsumexp(values))
    return weights / weights.sum()


def importance_diagnostics(log_weights, pareto=True):
    """Calculate raw importance ESS and an optional PSIS tail diagnostic.

    Parameters
    ----------
    log_weights : (K,) np.ndarray
        Unnormalized raw log importance weights.
    pareto : bool, optional
        Request ArviZ's Pareto-k diagnostic when ArviZ is installed.

    Returns
    -------
    diagnostics : dict
        Raw ESS, ESS fraction, largest normalized weight, and Pareto k.
        PSIS weights are discarded and never used for estimation. A missing
        or nonfinite Pareto k is represented by None and a status string.
    """
    values = np.asarray(log_weights, dtype=float)
    weights = normalize_log_weights(values)
    ess = float(1 / np.dot(weights, weights))
    result = dict(nodes=len(weights), finite_weights=int(np.isfinite(
        values).sum()), ess=ess, relative_ess=ess / len(weights),
        max_weight=float(weights.max()), pareto_k=None,
        pareto_status="disabled", psis_used_for_estimates=False)

    if not pareto:
        return result

    if len(weights) < 10:
        result["pareto_status"] = "too_few_nodes"
        return result

    if np.isfinite(values).all() and np.ptp(values) <= 64 * np.finfo(
            float).eps * max(1, np.max(np.abs(values))):
        result["pareto_status"] = "constant_tail"
        return result

    psis_values = values
    try:
        from arviz import psislw
    except ImportError:
        try:
            from arviz_stats.base import array_stats
        except ImportError:
            result["pareto_status"] = "arviz_unavailable"
            return result

        psislw = array_stats.psislw
        # The split API negates its input internally. Its LOO wrapper passes
        # negative log weights; legacy arviz.psislw accepts raw log weights.
        psis_values = -values

    try:
        _, pareto_k = psislw(psis_values.copy())
        pareto_k = float(np.asarray(pareto_k))
    except (ValueError, FloatingPointError, RuntimeError) as error:
        result["pareto_status"] = (
            "constant_tail" if "All tail values are the same" in str(error)
            else "failed")
        result["pareto_error"] = str(error)
        return result

    result["pareto_status"] = (
        "finite" if np.isfinite(pareto_k) else "nonfinite")
    if np.isfinite(pareto_k):
        result["pareto_k"] = pareto_k

    return result


def _sample_array(values, weights, axis):
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise ValueError("values must be a real numeric array")

    axis = operator.index(axis)
    if not -values.ndim <= axis < values.ndim:
        raise ValueError("axis is outside the dimensions of values")

    samples = np.moveaxis(values, axis, 0)
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or len(weights) != samples.shape[0]:
        raise ValueError("weights must match the length of the sample axis")

    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("weights must be finite and nonnegative")
    maximum = weights.max(initial=0)
    if maximum <= 0:
        raise ValueError("At least one weight must be positive")

    weights = weights / maximum
    weights /= weights.sum()
    return samples, weights


def weighted_moments(values, weights, axis=0, chunk_size=1024):
    """Calculate a weighted mean and population variance in sample chunks.

    Parameters
    ----------
    values : np.ndarray
        Real samples. Nonfinite values with zero weight are ignored.
    weights : (N,) np.ndarray
        Nonnegative, possibly unnormalized sample weights.
    axis : int, optional
        Sample axis, whose length is N.
    chunk_size : int, optional
        Maximum number of samples in temporary centered arrays.

    Returns
    -------
    mean, variance : np.ndarray
        Weighted moments with the sample axis removed. Variance uses the
        normalized empirical distribution without a Bessel correction.
    """
    samples, weights = _sample_array(values, weights, axis)
    chunk_size = operator.index(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    mean = np.zeros(samples.shape[1:], dtype=float)
    for first in range(0, len(weights), chunk_size):
        stop = first + chunk_size
        active = weights[first:stop] > 0
        block = samples[first:stop][active]
        if not np.isfinite(block).all():
            raise ValueError("Positive-weight samples must be finite")

        mean += np.tensordot(weights[first:stop][active], block, axes=1)

    variance = np.zeros_like(mean)
    for first in range(0, len(weights), chunk_size):
        stop = first + chunk_size
        active = weights[first:stop] > 0
        centered = samples[first:stop][active] - mean
        variance += np.tensordot(weights[first:stop][active], centered**2,
                                axes=1)

    return mean, variance


def weighted_quantile(values, probabilities, weights, axis=0):
    """Evaluate inverse empirical-CDF quantiles using O(N) working memory.

    Parameters
    ----------
    values : np.ndarray
        Real samples. Each nonsample coordinate is sorted separately.
    probabilities : float or np.ndarray
        Quantile probabilities in [0, 1].
    weights : (N,) np.ndarray
        Nonnegative, possibly unnormalized sample weights.
    axis : int, optional
        Sample axis, whose length is N.

    Returns
    -------
    quantiles : np.ndarray
        Shape probabilities.shape followed by values.shape with the sample
        axis removed. Scalar probabilities add no axis. Quantiles select the
        smallest value whose cumulative mass reaches the probability; zero
        selects the smallest positive-weight sample. No interpolation or
        smoothing is applied, and zero-weight samples are ignored.
    """
    samples, weights = _sample_array(values, weights, axis)
    probabilities = np.asarray(probabilities, dtype=float)
    if not np.isfinite(probabilities).all() or np.any(
            (probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be finite and lie in [0, 1]")

    active = weights > 0
    positive_weights = weights[active]
    shape = samples.shape[1:]
    result = np.empty((probabilities.size,) + shape, dtype=float)
    flat_probabilities = probabilities.ravel()

    for coordinate in np.ndindex(shape):
        column = samples[(slice(None),) + coordinate][active]
        if not np.isfinite(column).all():
            raise ValueError("Positive-weight samples must be finite")

        order = np.argsort(column, kind="stable")
        cumulative = np.cumsum(positive_weights[order])
        cumulative[-1] = 1.0
        indices = np.searchsorted(cumulative, flat_probabilities, side="left")
        result[(slice(None),) + coordinate] = column[order[indices]]

    return result.reshape(probabilities.shape + shape)


def return_coefficient(xi, period):
    """Compute the GEV return coefficient continuously through zero shape.

    Parameters
    ----------
    xi : float or np.ndarray
        GEV shape, with any broadcastable shape.
    period : float or np.ndarray
        Return period greater than one, in observed-block units.

    Returns
    -------
    coefficient : np.ndarray
        Coefficient c_T such that z_T = mu + c_T * exp(eta).
    """
    xi, period = np.broadcast_arrays(np.asarray(xi, dtype=float),
                                     np.asarray(period, dtype=float))
    if not np.isfinite(xi).all():
        raise ValueError("xi must be finite")
    if not np.isfinite(period).all() or np.any(period <= 1):
        raise ValueError("period must be finite and greater than one")

    g = -np.log(-np.log1p(-1 / period))
    u = xi * g
    small = np.abs(u) < 1e-6
    ratio = np.expm1(u) / np.where(small, 1.0, u)
    series = 1 + u / 2 + u**2 / 6 + u**3 / 24 + u**4 / 120
    return g * np.where(small, series, ratio)


def conditional_return_moments(mu, eta, covariance, xi, period):
    """Calculate exact return-level moments of Gaussian station predictors.

    Parameters
    ----------
    mu, eta : float or np.ndarray
        Conditional means of location and log-scale.
    covariance : (..., 2, 2) np.ndarray
        Conditional covariance of (mu, eta), broadcastable with the means.
    xi, period : float or np.ndarray
        Conditional shape and return period greater than one.

    Returns
    -------
    mean, variance : np.ndarray
        Conditional return-level moments, including location/log-scale
        covariance. These are exact for the conditional Gaussian model.
    """
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape[-2:] != (2, 2):
        raise ValueError("covariance must have trailing dimensions (2, 2)")
    if not np.isfinite(covariance).all() or not np.allclose(
            covariance, covariance.swapaxes(-1, -2)):
        raise ValueError("covariance must be finite and symmetric")
    if np.any(np.linalg.eigvalsh(covariance) < -1e-12):
        raise ValueError("covariance must be positive semidefinite")

    mu, eta = np.asarray(mu, dtype=float), np.asarray(eta, dtype=float)
    if not np.isfinite(mu).all() or not np.isfinite(eta).all():
        raise ValueError("Conditional predictor means must be finite")

    coefficient = return_coefficient(xi, period)
    eta_variance = np.maximum(covariance[..., 1, 1], 0)
    scale_mean = np.exp(eta + eta_variance / 2)
    mean = mu + coefficient * scale_mean
    variance = (
        covariance[..., 0, 0]
        + (coefficient * scale_mean)**2 * np.expm1(eta_variance)
        + 2 * coefficient * covariance[..., 0, 1] * scale_mean
    )
    return mean, np.maximum(variance, 0)


def signed_standardized_difference(mean, reference_mean, reference_sd):
    """Return (approximate mean - reference mean) / reference SD."""
    mean, reference_mean, reference_sd = np.broadcast_arrays(
        np.asarray(mean, dtype=float), np.asarray(reference_mean, dtype=float),
        np.asarray(reference_sd, dtype=float))
    if not np.isfinite(mean).all() or not np.isfinite(reference_mean).all():
        raise ValueError("Means must be finite")
    if not np.isfinite(reference_sd).all() or np.any(reference_sd <= 0):
        raise ValueError("Reference standard deviations must be positive")

    return (mean - reference_mean) / reference_sd
