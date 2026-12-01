"""Integrate P1 GEV fields and bound regional exceedance fractions."""
import math

import numba as nb
import numpy as np


@nb.njit(cache=False)
def weighted_exp_mean(eta, J):
    center = (eta[0] + eta[1] + eta[2]) / 3
    x0, x1, x2 = eta[0] - center, eta[1] - center, eta[2] - center
    e1 = x0 + x1 + x2
    e2 = x0 * x1 + x0 * x2 + x1 * x2
    e3 = x0 * x1 * x2
    total_J = J[0] + J[1] + J[2]
    de1 = J[0] * x0 + J[1] * x1 + J[2] * x2
    de2 = ((J[0] + J[1]) * x0 * x1
           + (J[0] + J[2]) * x0 * x2
           + (J[1] + J[2]) * x1 * x2)
    de3 = total_J * e3

    h1, h2, h3 = 1., 0., 0.
    d1, d2, d3 = 0., 0., 0.
    factor = 1 / 3
    result = total_J * factor
    radius = max(abs(x0), abs(x1), abs(x2))
    degree = 20
    if radius <= .02:
        degree = 7
    elif radius <= .1:
        degree = 10
    elif radius <= .25:
        degree = 13
    elif radius <= .5:
        degree = 16
    for order in range(1, degree + 1):
        h = e1 * h1 - e2 * h2 + e3 * h3
        d = (de1 * h1 + e1 * d1 - de2 * h2 - e2 * d2
             + de3 * h3 + e3 * d3)
        factor /= order + 3
        result += factor * (total_J * h + d)
        h3, h2, h1 = h2, h1, h
        d3, d2, d1 = d2, d1, d

    return math.exp(center) * result


@nb.njit(cache=False)
def affine_exceedance(values, J, weight, grid, prefix, partial):
    a, b, c = values
    ja, jb, jc = J
    if a > b:
        a, b, ja, jb = b, a, jb, ja
    if b > c:
        b, c, jb, jc = c, b, jc, jb
    if a > b:
        a, b, ja, jb = b, a, jb, ja

    mean_J = (ja + jb + jc) / 3
    first = np.searchsorted(grid, a)
    stop = np.searchsorted(grid, c)
    prefix[0] += weight * mean_J
    prefix[first] -= weight * mean_J
    for index in range(first, stop):
        x = grid[index]
        if x < b:
            t1, t2 = (x - a) / (b - a), (x - a) / (c - a)
            low_J = ja + (t1 * (jb - ja) + t2 * (jc - ja)) / 3
            value = mean_J - t1 * t2 * low_J
        else:
            t1, t2 = (c - x) / (c - a), (c - x) / (c - b)
            high_J = jc + (t1 * (ja - jc) + t2 * (jb - jc)) / 3
            value = t1 * t2 * high_J
        partial[index] += weight * value


@nb.njit(cache=False)
def split_values(values):
    a, b, c = values
    return (a + b) / 2, (b + c) / 2, (c + a) / 2


@nb.njit(cache=False)
def smooth_triangle(mu, eta, J, coefficient, weight):
    center = sum(eta) / 3
    if max(abs(eta[0] - center), abs(eta[1] - center),
           abs(eta[2] - center)) > 1:
        mab, mbc, mca = split_values(mu)
        eab, ebc, eca = split_values(eta)
        jab, jbc, jca = split_values(J)
        means = ((mu[0], mab, mca), (mab, mu[1], mbc),
                 (mca, mbc, mu[2]), (mab, mbc, mca))
        logs = ((eta[0], eab, eca), (eab, eta[1], ebc),
                (eca, ebc, eta[2]), (eab, ebc, eca))
        areas = ((J[0], jab, jca), (jab, J[1], jbc),
                 (jca, jbc, J[2]), (jab, jbc, jca))
        result = 0.
        for child in range(4):
            result += smooth_triangle(means[child], logs[child],
                areas[child], coefficient, weight / 4)
        return result

    sum_mu, sum_J = sum(mu), sum(J)
    mu_J = (sum_mu * sum_J + mu[0] * J[0]
            + mu[1] * J[1] + mu[2] * J[2]) / 12
    return weight * (mu_J + coefficient * weighted_exp_mean(eta, J))


@nb.njit(cache=False)
def integrate_triangle(mu, eta, J, coefficient, weight, grid, span,
                       depth, low_prefix, low_partial,
                       high_prefix, high_partial):
    eta_range = max(eta) - min(eta)
    if eta_range > span and depth < 10:
        mab, mbc, mca = split_values(mu)
        eab, ebc, eca = split_values(eta)
        jab, jbc, jca = split_values(J)
        means = ((mu[0], mab, mca), (mab, mu[1], mbc),
                 (mca, mbc, mu[2]), (mab, mbc, mca))
        logs = ((eta[0], eab, eca), (eab, eta[1], ebc),
                (eca, ebc, eta[2]), (eab, ebc, eca))
        areas = ((J[0], jab, jca), (jab, J[1], jbc),
                 (jca, jbc, J[2]), (jab, jbc, jca))
        average, leaves = 0., 0
        for child in range(4):
            value, count = integrate_triangle(means[child], logs[child],
                areas[child], coefficient, weight / 4, grid, span,
                depth + 1, low_prefix, low_partial,
                high_prefix, high_partial)
            average += value
            leaves += count
        return average, leaves

    eta_center = (eta[0] + eta[1] + eta[2]) / 3
    scale = coefficient * math.exp(eta_center)
    chord = (mu[0] + coefficient * math.exp(eta[0]),
             mu[1] + coefficient * math.exp(eta[1]),
             mu[2] + coefficient * math.exp(eta[2]))
    tangent = (mu[0] + scale * (1 + eta[0] - eta_center),
               mu[1] + scale * (1 + eta[1] - eta_center),
               mu[2] + scale * (1 + eta[2] - eta_center))
    affine_exceedance(tangent, J, weight, grid, low_prefix, low_partial)
    affine_exceedance(chord, J, weight, grid, high_prefix, high_partial)

    return 0., 1


@nb.njit(cache=False)
def interpolate_values(field, ids, barycentric):
    a = (field[ids[0]] * barycentric[0, 0]
         + field[ids[1]] * barycentric[0, 1]
         + field[ids[2]] * barycentric[0, 2])
    b = (field[ids[0]] * barycentric[1, 0]
         + field[ids[1]] * barycentric[1, 1]
         + field[ids[2]] * barycentric[1, 2])
    c = (field[ids[0]] * barycentric[2, 0]
         + field[ids[1]] * barycentric[2, 1]
         + field[ids[2]] * barycentric[2, 2])
    return a, b, c


@nb.njit(cache=False, parallel=True)
def integrate_draws(mu, eta, coefficients, ids, barycentric, J, weights,
                    offsets, grid, tolerance=1e-3, initial_span=.4):
    draws, regions = len(mu), len(offsets) - 1
    points = len(grid)
    means = np.empty((draws, regions))
    lower = np.empty((draws, regions, points))
    upper = np.empty_like(lower)
    leaves = np.empty((draws, regions), dtype=np.int64)
    passes = np.empty((draws, regions), dtype=np.int64)
    widths = np.empty((draws, regions))

    for draw in nb.prange(draws):
        for region in range(regions):
            mean = 0.
            for cell in range(offsets[region], offsets[region + 1]):
                mu_local = interpolate_values(mu[draw], ids[cell],
                                               barycentric[cell])
                eta_local = interpolate_values(eta[draw], ids[cell],
                                                barycentric[cell])
                jac = (J[cell, 0], J[cell, 1], J[cell, 2])
                mean += smooth_triangle(mu_local, eta_local, jac,
                    coefficients[draw], weights[cell])

            span = initial_span
            for iteration in range(8):
                low_prefix = np.zeros(points + 1)
                high_prefix = np.zeros(points + 1)
                low_partial = np.zeros(points)
                high_partial = np.zeros(points)
                count = 0
                for cell in range(offsets[region], offsets[region + 1]):
                    mu_local = interpolate_values(mu[draw], ids[cell],
                                                   barycentric[cell])
                    eta_local = interpolate_values(eta[draw], ids[cell],
                                                    barycentric[cell])
                    jac = (J[cell, 0], J[cell, 1], J[cell, 2])
                    value, number = integrate_triangle(mu_local, eta_local,
                        jac, coefficients[draw], weights[cell], grid, span,
                        0, low_prefix, low_partial, high_prefix, high_partial)
                    count += number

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
                span /= 2

            means[draw, region] = mean
            leaves[draw, region] = count
            passes[draw, region] = iteration + 1
            widths[draw, region] = gap

    return means, lower, upper, widths, leaves, passes
