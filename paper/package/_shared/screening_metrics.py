"""Untrained station rankings with fractional credit for cutoff ties."""
import numpy as np


def _ordered_groups(labels, scores):
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or labels.shape != scores.shape or not len(labels):
        raise ValueError('Labels and scores must be nonempty equal vectors')
    if (not np.isfinite(labels).all() or not np.isfinite(scores).all()
            or not np.isin(labels, [0, 1]).all()):
        raise ValueError('Labels must be binary and all values finite')

    order = np.argsort(-scores, kind='stable')
    labels, scores = labels[order].astype(float), scores[order]
    boundaries = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1,
                       len(labels)]
    return labels, boundaries


def ranking_curve(labels, scores):
    """Calculate expected capture at every integer inspection budget.

    Parameters
    ----------
    labels : (N,) np.ndarray
        Binary reference flags, used only to evaluate the ranking.
    scores : (N,) np.ndarray
        Approximation-only scores, with larger values inspected first.

    Returns
    -------
    inspection_fraction, capture_fraction : (N + 1,) np.ndarray
        Fractions inspected and captured at budgets zero through N. A
        partial score tie receives fractional credit. Capture fractions
        are undefined (NaN) when no reference flags exist.
    """
    ordered, boundaries = _ordered_groups(labels, scores)
    count, positives = len(ordered), ordered.sum()
    captured = np.zeros(count + 1)
    total = 0.
    for first, stop in zip(boundaries[:-1], boundaries[1:]):
        group_flags = ordered[first:stop].sum()
        slots = np.arange(stop - first + 1)
        captured[first:stop + 1] = total + slots * group_flags / (stop - first)
        total += group_flags

    inspection = np.arange(count + 1) / count
    capture = captured / positives if positives else np.full(count + 1,
                                                            np.nan)
    return inspection, capture


def rank_metrics(labels, scores, percentages=(5, 10, 20)):
    """Evaluate a station ranking without fitting a discrepancy classifier.

    The cutoff convention inspects ceil(p*N/100)
    stations and assign fractional credit to ties at the cutoff. Average
    precision uses whole score groups, matching the noninterpolated
    precision-recall definition.

    Parameters
    ----------
    labels : (N,) np.ndarray
        Binary MCMC-defined discrepancy flags.
    scores : (N,) np.ndarray
        Ranking scores, independent of the reference flags.
    percentages : iterable of float
        Inspection percentages in (0, 100].

    Returns
    -------
    metrics : dict
        Prevalence, average precision and capture/precision at each budget.
        Average precision and recall are NaN if no flags exist.
    """
    ordered, boundaries = _ordered_groups(labels, scores)
    count, positives = len(ordered), int(ordered.sum())
    cumulative, captured = 0., np.zeros(count + 1)
    recall, precision = [0.], [1.]
    average_precision = 0.
    for first, stop in zip(boundaries[:-1], boundaries[1:]):
        group_flags = ordered[first:stop].sum()
        slots = np.arange(stop - first + 1)
        captured[first:stop + 1] = (
            cumulative + slots * group_flags / (stop - first))
        cumulative += group_flags
        if positives:
            recall.append(cumulative / positives)
            precision.append(cumulative / stop)
            average_precision += group_flags / positives * cumulative / stop

    mean_precision = .5 * (np.asarray(precision[1:]) + precision[:-1])
    pr_auc = float(np.diff(recall) @ mean_precision) if positives else np.nan
    result = dict(stations=count, failures=positives,
                  prevalence=positives / count,
                  average_precision=(float(average_precision) if positives
                                     else np.nan),
                  pr_auc_trapezoid=pr_auc)
    seen = set()
    for percent in percentages:
        percent = float(percent)
        if (not np.isfinite(percent) or not 0 < percent <= 100
                or percent in seen):
            raise ValueError('Inspection percentages must be unique '
                             'in (0,100]')

        seen.add(percent)
        inspected = int(np.ceil(percent / 100 * count))
        prefix = f'top{percent:g}'
        included = float(captured[inspected])
        result.update({prefix + '_flagged': inspected,
                       prefix + '_captured': included,
                       prefix + '_recall': included / positives if positives
                       else np.nan,
                       prefix + '_precision': included / inspected})

    return result
