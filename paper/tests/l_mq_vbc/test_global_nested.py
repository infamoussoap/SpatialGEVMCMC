"""Public global, spatial, and nested correction equivalence checks."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import scipy.sparse as ss

from package.l_mq_vbc.basis import SpatialBasis
from package.l_mq_vbc.core import VBCSpatialGEV
from package.l_mq_vbc.variational import QuadratureEngine


class GaussianCentered:

    def __init__(self):
        self.n = 2
        self.B = ss.eye(2, format='csr')
        data = SimpleNamespace(values=np.array([.7, 1.1, .9, 1.3]),
                               station_index=np.array([0, 0, 1, 1]))
        self.source = SimpleNamespace(data=data, n_stations=2,
                                       xi_config=SimpleNamespace(xi_max=.5))

    def precisions(self, theta):
        return [ss.eye(2, format='csr'), ss.eye(2, format='csr')], None, None

    def parameters(self, mode, theta):
        return np.column_stack((mode[:2], mode[2:], np.full(2, theta[4])))


def gaussian_loglik(y, mu, eta, xi):
    return -.5 * ((y - mu)**2 + (y - eta)**2) - jnp.log(2 * jnp.pi)


def correction_problem(offset):
    model = GaussianCentered()
    target = np.array([.6, 2.2 / 3])
    mode = np.r_[target - 2 * np.asarray(offset),
                 target - np.asarray(offset)]
    fit = SimpleNamespace(theta_mean=np.zeros(5), field_mean=mode,
                           field_factor=None)
    laplace = SimpleNamespace(model=model, result=fit)
    correction = VBCSpatialGEV(laplace, fit=fit, max_rank=2)
    correction.basis = SpatialBasis(np.array([[0, 0], [1, 0]]), max_rank=2)
    correction.modal_covariance = np.tile(np.diag([.2, 1 / 3]), (2, 1, 1))
    engine = QuadratureEngine(model, log_likelihood=gaussian_loglik)

    return correction, engine, target


def test_global_equals_spatial_constant_direction():
    correction, engine, target = correction_problem(.1)
    global_result = correction.fit_global(engine=engine)
    spatial_result = correction.fit_spatial(rank=1, engine=engine)

    assert global_result.report['converged']
    assert spatial_result.report['converged']
    assert_allclose(global_result.coefficients, [.2, .1], atol=1e-12)
    assert_allclose(global_result.shift, spatial_result.shift, atol=1e-12)
    assert_allclose(global_result.station_shift, [[.2, .1], [.2, .1]],
                    atol=1e-12)
    assert_allclose(correction.fit.field_mean + global_result.shift,
                    np.tile(target, 2), atol=1e-12)


def test_single_nested_node_equals_modal_spatial_fit():
    correction, engine, target = correction_problem([.1, .2])
    modal = correction.fit_spatial(rank=2, engine=engine)
    covariance = correction.modal_covariance[None].copy()
    unchanged = covariance.copy()
    nodes = correction.fit.theta_mean[None].copy()
    modes = correction.fit.field_mean[None].copy()
    nested = correction.fit_nested(nodes, modes, covariance, [3], rank=2,
                                     progress=False, engine=engine)

    assert_allclose(nested['weights'], [1], atol=0)
    assert_allclose(nested['coefficients'][0], modal.coefficients, atol=1e-12)
    assert_allclose(nested['field_shifts'][0], modal.shift, atol=1e-12)
    assert_allclose(nested['station_shifts'][0], modal.station_shift,
                    atol=1e-12)
    assert_allclose(modes[0] + nested['field_shifts'][0], np.tile(target, 2),
                    atol=1e-12)
    assert_allclose(covariance, unchanged, atol=0)
    assert_allclose(modes[0], correction.fit.field_mean, atol=0)


def test_nested_preserves_relative_weights_and_fixed_covariance():
    correction, engine, target = correction_problem([.1, .2])
    nodes = np.zeros((2, 5))
    nodes[1, 4] = .1
    modes = np.repeat(correction.fit.field_mean[None], 2, axis=0)
    modes[1, 2:] += .05
    covariance = np.repeat(correction.modal_covariance[None], 2, axis=0)
    original_covariance = covariance.copy()
    original_modes = modes.copy()
    result = correction.fit_nested(nodes, modes, covariance, [9, 3], rank=2,
                                     progress=False, engine=engine)

    assert_allclose(result['weights'], [.75, .25], atol=0)
    for i in range(2):
        assert_allclose(modes[i] + result['field_shifts'][i],
                        np.tile(target, 2), atol=1e-12)

    assert_allclose(covariance, original_covariance, atol=0)
    assert_allclose(modes, original_modes, atol=0)
    assert all(report['covariance_updated'] is False
               for report in result['reports'])
