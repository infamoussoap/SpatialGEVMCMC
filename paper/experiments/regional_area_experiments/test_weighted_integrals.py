"""Independently verify affine-Jacobian regional integration formulas."""
import itertools
import json

import numpy as np


def triangle_rule(order):
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x + 1) / 2, w / 2
    u, v = np.meshgrid(x, x, indexing='ij')
    bary = np.stack((1 - u - (1 - u) * v, u, (1 - u) * v), axis=-1)
    weights = 2 * w[:, None] * w[None, :] * (1 - u)
    return bary.reshape(-1, 3), weights.ravel()


def weighted_exceedance(values, jacobian, thresholds):
    order = np.argsort(values)
    a, b, c = np.asarray(values)[order]
    ja, jb, jc = np.asarray(jacobian)[order]
    jmean = (ja + jb + jc) / 3
    result = []

    for x in thresholds:
        if x < a:
            fraction = 1.
        elif x >= c:
            fraction = 0.
        elif x < b:
            tab, tac = (x - a) / (b - a), (x - a) / (c - a)
            local_mean = ja + (tab * (jb - ja) + tac * (jc - ja)) / 3
            fraction = 1 - tab * tac * local_mean / jmean
        else:
            tca, tcb = (c - x) / (c - a), (c - x) / (c - b)
            local_mean = jc + (tca * (ja - jc) + tcb * (jb - jc)) / 3
            fraction = tca * tcb * local_mean / jmean

        result.append(fraction)

    return np.asarray(result)


def clipping_exceedance(values, jacobian, threshold):
    xy = np.array([[0., 0.], [1., 0.], [0., 1.]])
    polygon = [np.r_[point, value, j] for point, value, j in
               zip(xy, values, jacobian)]
    clipped = []

    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        before, after = start[2] > threshold, end[2] > threshold
        if before != after:
            t = (threshold - start[2]) / (end[2] - start[2])
            clipped.append(start + t * (end - start))
        if after:
            clipped.append(end)

    weighted_area = 0.
    for i in range(1, len(clipped) - 1):
        points = np.array([clipped[0], clipped[i], clipped[i + 1]])
        first, second = points[1, :2] - points[0, :2], (
            points[2, :2] - points[0, :2])
        area = abs(first[0] * second[1] - first[1] * second[0]) / 2
        weighted_area += area * points[:, 3].mean()

    return weighted_area / (np.asarray(jacobian).mean() / 2)


def weighted_linear_mean(mu, jacobian):
    return (mu.sum(axis=-1) * jacobian.sum(axis=-1)
            + (mu * jacobian).sum(axis=-1)) / 12


def weighted_exp_series(eta, jacobian, degree=24):
    m = eta.mean(axis=-1)
    delta = eta - m[..., None]
    sj = jacobian.sum(axis=-1)
    e1 = delta.sum(axis=-1)
    e2 = (delta[..., 0] * delta[..., 1]
          + delta[..., 0] * delta[..., 2]
          + delta[..., 1] * delta[..., 2])
    e3 = delta.prod(axis=-1)
    de1 = (jacobian * delta).sum(axis=-1)
    de2 = ((jacobian[..., 0] + jacobian[..., 1])
           * delta[..., 0] * delta[..., 1]
           + (jacobian[..., 0] + jacobian[..., 2])
           * delta[..., 0] * delta[..., 2]
           + (jacobian[..., 1] + jacobian[..., 2])
           * delta[..., 1] * delta[..., 2])
    de3 = sj * e3

    h0, h1, h2 = np.ones_like(m), np.zeros_like(m), np.zeros_like(m)
    d0, d1, d2 = np.zeros_like(m), np.zeros_like(m), np.zeros_like(m)
    total, denominator = sj / 3, 6.

    for n in range(1, degree + 1):
        h = e1 * h0 - e2 * h1 + e3 * h2
        d = (de1 * h0 + e1 * d0 - de2 * h1 - e2 * d1
             + de3 * h2 + e3 * d2)
        denominator *= n + 3
        total += 2 * (sj * h + d) / denominator
        h2, h1, h0 = h1, h0, h
        d2, d1, d0 = d1, d0, d

    return np.exp(m) * total


def check_exceedance():
    rng = np.random.default_rng(20261028)
    cases = [(np.array([0., 0., 0.]), np.array([.8, 1., 1.3])),
             (np.array([0., 0., 3.]), np.array([.1, .4, 2.])),
             (np.array([0., 3., 3.]), np.array([3., .8, .2])),
             (np.array([0., 1e-12, 1.]), np.array([.5, .9, 1.7]))]
    cases += [(rng.normal(size=3), np.exp(rng.normal(size=3)))
              for _ in range(100)]
    maximum = 0.

    for values, jacobian in cases:
        thresholds = np.unique(np.r_[
            np.linspace(values.min() - 1, values.max() + 1, 31), values])
        expected = np.array([clipping_exceedance(values, jacobian, x)
                             for x in thresholds])
        actual = weighted_exceedance(values, jacobian, thresholds)
        maximum = max(maximum, float(abs(expected - actual).max()))
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
        assert np.all(actual >= -1e-14) and np.all(actual <= 1 + 1e-14)
        assert np.all(np.diff(actual) <= 1e-14)

        for permutation in itertools.permutations(range(3)):
            permutation = list(permutation)
            permuted = weighted_exceedance(
                values[permutation], jacobian[permutation], thresholds)
            np.testing.assert_allclose(permuted, actual, atol=1e-14)

    return dict(cases=len(cases), maximum_absolute_error=maximum)


def check_smooth_integrals():
    rng = np.random.default_rng(20261029)
    eta = rng.normal(size=(300, 3))
    eta -= eta.mean(axis=1, keepdims=True)
    eta *= rng.uniform(.001, 2, size=(300, 1)) / np.max(
        abs(eta), axis=1, keepdims=True)
    eta += rng.uniform(-3, 6, size=(300, 1))
    eta = np.vstack((eta, np.full((3, 3), 4.)))
    jacobian = np.exp(rng.normal(size=eta.shape))
    mu = rng.normal(25, 20, size=eta.shape)
    bary, weights = triangle_rule(30)

    jq = jacobian @ bary.T
    muq = mu @ bary.T
    etaq = eta @ bary.T
    linear_reference = (muq * jq) @ weights
    exp_reference = (np.exp(etaq) * jq) @ weights
    linear = weighted_linear_mean(mu, jacobian)
    exponential = weighted_exp_series(eta, jacobian)
    np.testing.assert_allclose(linear, linear_reference,
                               rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(exponential, exp_reference,
                               rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(exponential[-3:],
        np.exp(4.) * jacobian[-3:].mean(axis=1), rtol=3e-14)

    return dict(cases=len(eta),
        linear_maximum_absolute_error=float(abs(linear - linear_reference)
                                             .max()),
        exp_maximum_relative_error=float(abs(exponential / exp_reference
                                             - 1).max()))


def check_convex_envelopes():
    rng = np.random.default_rng(20261030)
    weights = rng.dirichlet(np.ones(3), size=2000)
    minimum_lower_gap, minimum_upper_gap = np.inf, np.inf

    for _ in range(100):
        mu = rng.normal(30, 10, size=3)
        eta = rng.normal(3, .7, size=3)
        k = rng.uniform(1.8, 18)
        center = eta.mean()
        lower = mu + k * np.exp(center) * (1 + eta - center)
        upper = mu + k * np.exp(eta)
        actual = weights @ mu + k * np.exp(weights @ eta)
        lower_gap = actual - weights @ lower
        upper_gap = weights @ upper - actual
        assert np.all(lower_gap >= -1e-12)
        assert np.all(upper_gap >= -1e-12)
        minimum_lower_gap = min(minimum_lower_gap, lower_gap.min())
        minimum_upper_gap = min(minimum_upper_gap, upper_gap.min())

    return dict(cases=100, points_per_case=len(weights),
        minimum_lower_gap=float(minimum_lower_gap),
        minimum_upper_gap=float(minimum_upper_gap))


def test_weighted_exceedance_geometry():
    check_exceedance()


def test_weighted_smooth_integrals():
    check_smooth_integrals()


def test_convex_envelopes():
    check_convex_envelopes()


def check_geometry():
    import shapely
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    import region_geometry as geometry

    triangles = shapely.polygons(np.array([
        [[0., 0.], [2., 0.], [2., 2.]],
        [[0., 0.], [2., 2.], [0., 2.]]]))
    mainland = Polygon([(.1, .1), (1.9, .1), (1.9, 1.9), (.1, 1.9)],
        holes=[[([.8, .8]), ([1.2, .8]), ([1.2, 1.2]), ([.8, 1.2])]])
    island = Polygon([(1.95, 1.95), (1.9501, 1.95), (1.95, 1.9501)])
    region = mainland.union(island)
    vertices, parents, indices, report = geometry.clip_region(
        region, 0, triangles, STRtree(triangles))
    centroids = shapely.points(vertices.mean(axis=1))
    assert shapely.covers(region, centroids).all()
    assert shapely.covers(island, centroids).any()
    np.testing.assert_allclose(
        geometry.native_area(vertices).sum(), region.area, atol=1e-14)

    coordinates = np.array([[[4000., 2000.], [4100., 2000.],
                              [4000., 2100.]]])
    projection = geometry.AreaProjection(3347)
    refined = geometry.refine_jacobian(coordinates, np.array([0]),
                                      np.array([0]), projection)
    assert refined[4].max() <= geometry.JACOBIAN_TOLERANCE
    np.testing.assert_allclose(geometry.native_area(refined[0]).sum(),
                               geometry.native_area(coordinates).sum())
    assert len(refined[0]) > 1
    return dict(positive_island_preserved=True, hole_excluded=True,
        clipped_triangles=len(vertices), refined_triangles=len(refined[0]),
        maximum_jacobian_relative_residual=float(refined[4].max()))


def test_clipped_holes_and_jacobian():
    check_geometry()


if __name__ == '__main__':
    print(json.dumps(dict(exceedance=check_exceedance(),
        smooth=check_smooth_integrals(), envelopes=check_convex_envelopes(),
        geometry=check_geometry()), indent=2))
