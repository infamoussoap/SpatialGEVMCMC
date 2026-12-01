"""Descriptive posterior distances with paired, chain-aware uncertainty."""
import hashlib
import operator

import numpy as np


def _sample_vector(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(name + ' must be a finite vector of at least '
                         'two draws')

    return values


class _CDFPlan:
    """Reuse one pooled support for exact weighted empirical distances."""

    def __init__(self, samples, reference):
        self.samples = _sample_vector(samples, 'Approximation')
        self.reference = _sample_vector(reference, 'Reference')
        self.n, self.m = len(self.samples), len(self.reference)
        pooled = np.r_[self.samples, self.reference]
        self.support, inverse = np.unique(pooled, return_inverse=True)
        self.sample_groups = inverse[:self.n]
        self.reference_groups = inverse[self.n:]
        self.widths = np.diff(self.support)

    def evaluate(self, sample_counts=None, reference_counts=None):
        count = len(self.support)
        left = np.bincount(self.sample_groups, weights=sample_counts,
                           minlength=count)
        right = np.bincount(self.reference_groups, weights=reference_counts,
                            minlength=count)
        difference = (np.cumsum(left) / left.sum()
                      - np.cumsum(right) / right.sum())
        difference[-1] = 0.
        absolute = abs(difference)
        distance = float(absolute[:-1] @ self.widths)
        return distance, float(absolute.max())


def empirical_distances(samples, reference):
    """Return exact empirical W1 and maximum CDF discrepancy.

    Parameters
    ----------
    samples, reference : (N,) and (M,) np.ndarray
        Finite scalar posterior draws. Sample sizes may differ.

    Returns
    -------
    wasserstein, cdf_distance : float
        Integral and supremum of the absolute empirical CDF difference.
        Tied values enter both CDFs together. No test or p-value is formed.
    """
    return _CDFPlan(samples, reference).evaluate()


def distribution_comparison(samples, reference, exact_mean=None):
    """Compare scalar posterior distributions in reference-SD units.

    Parameters
    ----------
    samples, reference : (N,) and (M,) np.ndarray
        Scalar approximate and matching MCMC posterior draws.
    exact_mean : float, optional
        Analytic approximation mean, when available. Distances still use
        empirical distributions; only the mean-error summary uses this.

    Returns
    -------
    comparison : dict
        Moments, central 95% endpoints/content and descriptive W1/K values.
    """
    plan = _CDFPlan(samples, reference)
    samples, reference = plan.samples, plan.reference
    target_sd = reference.std(ddof=1)
    if target_sd <= 0 or not np.isfinite(target_sd):
        raise ValueError('Reference posterior SD must be positive')

    draw_mean = float(samples.mean())
    mean = draw_mean if exact_mean is None else float(exact_mean)
    if not np.isfinite(mean):
        raise ValueError('Approximation mean must be finite')

    lower, median, upper = np.quantile(
        samples, [.025, .5, .975], method='inverted_cdf')
    target_lower, target_median, target_upper = np.quantile(
        reference, [.025, .5, .975], method='inverted_cdf')
    included = (reference >= lower) & (reference <= upper)
    distance, cdf_distance = plan.evaluate()
    return dict(
        mean=mean, draw_mean=draw_mean, sd=float(samples.std(ddof=1)),
        lower_95=float(lower), median=float(median), upper_95=float(upper),
        mcmc_mean=float(reference.mean()), mcmc_sd=float(target_sd),
        mcmc_lower_95=float(target_lower),
        mcmc_median=float(target_median), mcmc_upper_95=float(target_upper),
        standardized_mean_error=float((mean - reference.mean()) / target_sd),
        sd_ratio=float(samples.std(ddof=1) / target_sd),
        interval_content=float(included.mean()), wasserstein=distance,
        w1_standardized=float(distance / target_sd),
        cdf_distance=cdf_distance)


def chain_block_indices(sample_count, chains, block_size, rng):
    """Resample circular blocks independently inside each retained chain.

    Parameters
    ----------
    sample_count, chains, block_size : int
        Flattened reference count, chain count and circular block length.
    rng : np.random.Generator
        Explicit random generator, allowing paired and reproducible use.

    Returns
    -------
    indices : (sample_count,) np.ndarray
        Indices retaining chain order and exactly the original chain sizes.
        Circular wrapping occurs within a chain, never between chains.
    """
    sample_count, chains = operator.index(sample_count), operator.index(chains)
    block_size = operator.index(block_size)
    if chains < 1 or sample_count % chains or sample_count // chains < 2:
        raise ValueError('Reference must contain complete nontrivial chains')

    draws = sample_count // chains
    if not 1 <= block_size <= draws:
        raise ValueError('Block size must be between one and chain length')

    blocks = (draws + block_size - 1) // block_size
    starts = rng.integers(draws, size=(chains, blocks))
    offsets = np.arange(block_size)
    local = (starts[:, :, None] + offsets) % draws
    local = local.reshape(chains, -1)[:, :draws]
    return (local + np.arange(chains)[:, None] * draws).ravel()


def _uncertainty_fields(values, prefix):
    lower, upper = np.quantile(values, [.025, .975])
    return {prefix + '_mcse': float(values.std(ddof=1)),
            prefix + '_ci_lower': float(lower),
            prefix + '_ci_upper': float(upper)}


def paired_distance_uncertainty(method_samples, reference, chains=5,
                                replicates=200, block_size=250,
                                seed=0, baseline='MQ',
                                return_replicates=False):
    """Estimate W1/K Monte Carlo uncertainty with shared resampling.

    Approximation rows are IID joint innovations and are resampled together
    across methods. Reference rows use independent circular blocks within
    each retained MCMC chain; the same reference resample is reused across
    methods. The reference SD is reestimated in each replicate. Percentile
    intervals describe Monte Carlo uncertainty conditional on the retained
    chains and the selected block length, not approximation accuracy.

    Parameters
    ----------
    method_samples : dict of (N,) np.ndarray
        Method names and paired scalar approximation draws in shared order.
    reference : (M,) np.ndarray
        Scalar MCMC draws, flattened in chain/time order.
    chains, replicates, block_size : int
        Chain count, bootstrap replicate count and reference block length.
    seed : int
        Reproducible bootstrap seed.
    baseline : str
        Method used for paired differences; defaults to uncorrected MQ.
    return_replicates : bool
        Return per-method W1/K/SD-ratio replicate arrays for paired contrasts
        with another functional using the same dimensions and seed.

    Returns
    -------
    result : dict
        Per-method points/MCSEs/95% intervals, paired distance changes and
        the complete resampling configuration. A bootstrap SD is the MCSE
        estimate; it is not divided by sqrt(replicates).
    """
    reference = _sample_vector(reference, 'Reference')
    replicates = operator.index(replicates)
    if replicates < 2:
        raise ValueError('At least two bootstrap replicates are required')
    if not method_samples or baseline not in method_samples:
        raise ValueError('A nonempty method mapping must contain the baseline')

    plans = {name: _CDFPlan(values, reference)
             for name, values in method_samples.items()}
    sample_sizes = {plan.n for plan in plans.values()}
    if len(sample_sizes) != 1:
        raise ValueError('Approximation draws must have shared paired rows')

    rng = np.random.default_rng(seed)
    chain_block_indices(len(reference), chains, block_size, rng)
    rng = np.random.default_rng(seed)
    sample_count = next(iter(sample_sizes))
    target_sd = reference.std(ddof=1)
    if target_sd <= 0 or not np.isfinite(target_sd):
        raise ValueError('Reference posterior SD must be positive')

    points, bootstrap, sample_centered, sample_squares = {}, {}, {}, {}
    for name, plan in plans.items():
        distance, cdf_distance = plan.evaluate()
        points[name] = dict(wasserstein=distance,
                            w1_standardized=distance / target_sd,
                            cdf_distance=cdf_distance,
                            sd_ratio=float(plan.samples.std(ddof=1)
                                           / target_sd))
        bootstrap[name] = np.empty((replicates, 3))
        sample_centered[name] = plan.samples - plan.samples.mean()
        sample_squares[name] = sample_centered[name]**2

    centered = reference - reference.mean()
    square = centered**2
    index_digest = hashlib.sha256()
    for replicate in range(replicates):
        approximate_indices = rng.integers(sample_count, size=sample_count)
        approximate_counts = np.bincount(approximate_indices,
                                          minlength=sample_count)
        indices = chain_block_indices(len(reference), chains, block_size, rng)
        reference_counts = np.bincount(indices, minlength=len(reference))
        index_digest.update(approximate_indices.tobytes())
        index_digest.update(indices.tobytes())
        mean_shift = reference_counts @ centered / len(reference)
        variance = ((reference_counts @ square
                     - len(reference) * mean_shift**2) / (len(reference) - 1))
        if variance <= 0:
            raise ValueError('A bootstrap reference has zero posterior SD')

        denominator = np.sqrt(variance)
        for name, plan in plans.items():
            distance, cdf_distance = plan.evaluate(approximate_counts,
                                                  reference_counts)
            sample_shift = (approximate_counts @ sample_centered[name]
                            / sample_count)
            sample_variance = ((approximate_counts @ sample_squares[name]
                                - sample_count * sample_shift**2)
                               / (sample_count - 1))
            ratio = np.sqrt(max(0., sample_variance)) / denominator
            bootstrap[name][replicate] = (distance / denominator,
                                          cdf_distance, ratio)

    methods, changes = {}, {}
    metrics = ('w1_standardized', 'cdf_distance', 'sd_ratio')
    for name, values in bootstrap.items():
        methods[name] = dict(points[name])
        for column, metric in enumerate(metrics):
            methods[name].update(_uncertainty_fields(values[:, column],
                                                     metric))

        if name == baseline:
            continue

        paired = values - bootstrap[baseline]
        changes[name] = dict(baseline=baseline)
        for column, metric in enumerate(metrics):
            prefix = 'delta_' + metric
            changes[name][prefix] = float(points[name][metric]
                                          - points[baseline][metric])
            changes[name].update(_uncertainty_fields(paired[:, column],
                                                      prefix))

    configuration = dict(
        replicates=replicates, seed=int(seed), reference_chains=int(chains),
        reference_draws_per_chain=len(reference) // chains,
        reference_block_size=int(block_size),
        reference_resampling='circular blocks within each retained chain',
        approximation_resampling='IID rows paired across methods',
        reference_resamples_shared_across_methods=True,
        reference_sd_reestimated=True,
        resampling_depends_on_sample_values=False,
        resampling_index_sha256=index_digest.hexdigest(),
        interval='bootstrap percentile 95%; Monte Carlo uncertainty only',
        independent_chain_runs_added=False)
    result = dict(methods=methods, paired_changes=changes,
                  configuration=configuration)
    if return_replicates:
        result['replicates'] = {
            name: {metric: values[:, column].copy()
                   for column, metric in enumerate(metrics)}
            for name, values in bootstrap.items()}

    return result
