"""Incrementally refine the frozen regional exceedance quadrature kernel.

Only cell contributions that change under global span halving are replaced.
The finite-element fields, smooth integral, affine bounds and stopping rule
are inherited from the unchanged primitive functions in integrals.py.
"""
import numba as nb
import numpy as np

from integrals import (integrate_triangle, interpolate_values, smooth_triangle)


@nb.njit(cache=False, boundscheck=True)
def save_candidates(ids, ranges, count, cell, eta_range):
    capacity = len(ids)
    if count == capacity:
        capacity = max(16, 2 * capacity)
        grown_ids = np.empty(capacity, dtype=np.int64)
        grown_ranges = np.empty(capacity)
        grown_ids[:count] = ids
        grown_ranges[:count] = ranges
        ids, ranges = grown_ids, grown_ranges
    ids[count], ranges[count] = cell, eta_range
    return ids, ranges, capacity


@nb.njit(cache=False, parallel=True)
def integrate_profiled(mu, eta, coefficients, ids, barycentric, J, weights,
                       offsets, grid, tolerance=1e-3, initial_span=.4):
    draws, regions = len(mu), len(offsets) - 1
    points = len(grid)
    means = np.empty((draws, regions))
    lower = np.empty((draws, regions, points))
    upper = np.empty_like(lower)
    leaves = np.empty((draws, regions), dtype=np.int64)
    passes = np.empty((draws, regions), dtype=np.int64)
    widths = np.empty((draws, regions))
    statistics = np.empty((draws, regions, 4), dtype=np.int64)
    minimum_span = initial_span / 128

    for draw in nb.prange(draws):
        for region in range(regions):
            low_prefix = np.zeros(points + 1)
            high_prefix = np.zeros(points + 1)
            low_partial = np.zeros(points)
            high_partial = np.zeros(points)
            candidate_ids = np.empty(16, dtype=np.int64)
            candidate_ranges = np.empty(16)
            capacity = 16
            candidates, count, mean = 0, 0, 0.

            for cell in range(offsets[region], offsets[region + 1]):
                mu_local = interpolate_values(mu[draw], ids[cell],
                                               barycentric[cell])
                eta_local = interpolate_values(eta[draw], ids[cell],
                                                barycentric[cell])
                jac = (J[cell, 0], J[cell, 1], J[cell, 2])
                mean += smooth_triangle(mu_local, eta_local, jac,
                    coefficients[draw], weights[cell])
                value, number = integrate_triangle(mu_local, eta_local,
                    jac, coefficients[draw], weights[cell], grid,
                    initial_span, 0, low_prefix, low_partial,
                    high_prefix, high_partial)
                count += number
                eta_range = max(eta_local) - min(eta_local)
                if eta_range > minimum_span:
                    candidate_ids, candidate_ranges, capacity = (
                        save_candidates(candidate_ids, candidate_ranges,
                                          candidates, cell, eta_range))
                    candidates += 1

            span, replacements = initial_span, 0
            for iteration in range(8):
                if iteration:
                    old_span = span
                    span /= 2
                    for index in range(candidates):
                        if candidate_ranges[index] <= span:
                            continue
                        cell = candidate_ids[index]
                        mu_local = interpolate_values(mu[draw], ids[cell],
                                                       barycentric[cell])
                        eta_local = interpolate_values(eta[draw], ids[cell],
                                                        barycentric[cell])
                        jac = (J[cell, 0], J[cell, 1], J[cell, 2])
                        value, old_count = integrate_triangle(
                            mu_local, eta_local, jac, coefficients[draw],
                            -weights[cell], grid, old_span, 0,
                            low_prefix, low_partial, high_prefix, high_partial)
                        value, new_count = integrate_triangle(
                            mu_local, eta_local, jac, coefficients[draw],
                            weights[cell], grid, span, 0,
                            low_prefix, low_partial, high_prefix, high_partial)
                        count += new_count - old_count
                        replacements += 1

                prefix_low, prefix_high, gap = 0., 0., 0.
                for index in range(points):
                    prefix_low += low_prefix[index]
                    prefix_high += high_prefix[index]
                    low = prefix_low + low_partial[index]
                    high = prefix_high + high_partial[index]
                    lower[draw, region, index] = max(0., min(1., low))
                    upper[draw, region, index] = max(0., min(1., high))
                    gap = max(gap, high - low)
                if gap <= tolerance:
                    break

            means[draw, region] = mean
            leaves[draw, region] = count
            passes[draw, region] = iteration + 1
            widths[draw, region] = gap
            statistics[draw, region, 0] = candidates
            statistics[draw, region, 1] = replacements
            statistics[draw, region, 2] = capacity
            statistics[draw, region, 3] = offsets[region + 1] - offsets[region]

    return means, lower, upper, widths, leaves, passes, statistics


def integrate_draws(mu, eta, coefficients, ids, barycentric, J, weights,
                    offsets, grid, tolerance=1e-3, initial_span=.4):
    """Return the same six-array interface as the frozen reference kernel."""
    result = integrate_profiled(mu, eta, coefficients, ids, barycentric, J,
        weights, offsets, grid, tolerance=tolerance, initial_span=initial_span)
    return result[:6]
