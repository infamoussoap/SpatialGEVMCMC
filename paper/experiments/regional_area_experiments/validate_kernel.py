"""Compare compiled regional integrals with independent reference checks."""
import json
from pathlib import Path

import numba
import numpy as np

from integrals import affine_exceedance, integrate_draws, weighted_exp_mean
from test_weighted_integrals import clipping_exceedance, triangle_rule


def main():
    rng = np.random.default_rng(20261028)
    numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
    maximum = 0.
    cases = [np.zeros(3), np.array([0., 0., 3.]),
             np.array([0., 3., 3.]), np.array([0., 1e-12, 1.])]
    cases += list(rng.normal(size=(100, 3)))
    for values in cases:
        J = np.exp(rng.normal(size=3))
        grid = np.unique(np.r_[np.linspace(values.min() - 1,
            values.max() + 1, 31), values])
        prefix, partial = np.zeros(len(grid) + 1), np.zeros(len(grid))
        affine_exceedance(tuple(values), tuple(J), 1 / J.mean(), grid,
                           prefix, partial)
        actual = np.cumsum(prefix)[:-1] + partial
        expected = np.array([clipping_exceedance(values, J, x) for x in grid])
        np.testing.assert_allclose(actual, expected, atol=3e-14, rtol=3e-13)
        maximum = max(maximum, float(abs(actual - expected).max()))

    bary, weights = triangle_rule(30)
    eta = rng.normal(3, .7, size=(100, 3))
    J = rng.uniform(.5, 1.5, size=(100, 3))
    expected = (np.exp(eta @ bary.T) * (J @ bary.T)) @ weights
    actual = np.array([weighted_exp_mean(tuple(e), tuple(j))
                       for e, j in zip(eta, J)])
    np.testing.assert_allclose(actual, expected, rtol=1e-12)

    mu = rng.normal(30, 10, size=(100, 3))
    coefficient = rng.uniform(2, 12, size=100)
    jac = np.array([[.98, 1., 1.02]])
    args = (np.array([[0, 1, 2]]), np.eye(3)[None], jac,
            np.ones(1), np.array([0, 1]), np.linspace(0, 200, 81))
    means, lower, upper, widths, _, _ = integrate_draws(
        mu, eta, coefficient, *args, tolerance=1e-4)
    eq = np.exp(eta @ bary.T)
    jq = jac @ bary.T
    expected_means = ((mu @ bary.T + coefficient[:, None] * eq)
                       * jq) @ weights
    np.testing.assert_allclose(means[:, 0], expected_means, rtol=1e-12)
    assert widths.max() <= 1e-4 + 1e-12
    assert (lower <= upper + 1e-12).all()
    assert (np.diff(lower, axis=-1) <= 1e-12).all()
    assert (np.diff(upper, axis=-1) <= 1e-12).all()

    numba.set_num_threads(1)
    serial = integrate_draws(mu[:3], eta[:3], coefficient[:3], *args,
                             tolerance=1e-4)
    np.testing.assert_array_equal(serial[0], means[:3])
    np.testing.assert_array_equal(serial[1], lower[:3])
    np.testing.assert_array_equal(serial[2], upper[:3])
    report = dict(passed=True, affine_cases=len(cases), smooth_cases=100,
        convex_cases=100, affine_maximum_absolute_error=maximum,
        exp_maximum_relative_error=float(abs(actual / expected - 1).max()),
        mean_maximum_absolute_error=float(abs(means[:, 0]
                                              - expected_means).max()),
        maximum_exceedance_bound_width=float(widths.max()),
        serial_parallel_identical=True)
    Path(__file__).with_name('kernel_validation.json').write_text(
        json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
