"""Joint-field translation identities for paired MQ summaries."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
import scipy.sparse as ss

from package.l_mq_vbc import MQSummaryProvider, metrics_pass


def make_provider(folder):
    model = SimpleNamespace(n_vertices=2, n_stations=2,
                             B=ss.eye(2, format='csr'), intercepts=[3., .1],
                             xi_config=SimpleNamespace(xi_max=.5))
    mode = np.array([.1, -.2, .2, -.1])
    station_covariance = np.tile([[.3, .06], [.06, .04]], (2, 1, 1))
    covariance = np.diag([.3, .3, .04, .04])
    covariance[0, 2] = covariance[2, 0] = .06
    covariance[1, 3] = covariance[3, 1] = .06

    def draw(draws, seed, batch_size):
        rng = np.random.default_rng(seed)
        fields = mode + rng.multivariate_normal(np.zeros(4), covariance,
                                                size=draws)
        for first in range(0, draws, batch_size):
            values = fields[first:first + batch_size]
            yield values, np.zeros((len(values), 5))

    fit = SimpleNamespace(field_mean=mode, theta_mean=np.zeros(5),
                           theta_covariance=np.zeros((5, 5)),
                           sensitivity=np.zeros((4, 5)), draw=draw)
    regions = {'all': np.ones(2, dtype=bool)}
    return MQSummaryProvider(fit, model, station_covariance, regions, folder,
                              draws=256, station_batch=1).prepare()


def test_location_translation_moves_all_paired_return_summaries(tmp_path):
    provider = make_provider(tmp_path)
    zero = np.zeros((2, 2))
    shift = np.tile([.7, 0.], (2, 1))
    original = provider.summarize(zero)
    shifted = provider.summarize(shift)

    for name in ['z100_mean', 'station_upper', 'regional_mean',
                 'regional_samples', 'regional_quantiles']:
        assert_allclose(shifted[name], original[name] + .7, atol=1e-12)

    assert_allclose(shifted['mu_mean'], provider.base_mu + .7)
    assert_allclose(shifted['eta_mean'], provider.base_eta)
    metrics = provider.compare(zero, shift)
    assert_allclose(metrics['mu_rms'], .7 / np.sqrt(.3))
    assert_allclose(metrics['eta_rms'], 0.)
    assert not metrics_pass(metrics)


def test_joint_translation_obeys_exact_return_mean_identity(tmp_path):
    provider = make_provider(tmp_path)
    shift = np.array([[.7, .2], [-.3, -.1]])
    actual = provider.summarize(shift)
    expected = (provider.base_mu + shift[:, 0]
                + provider.gamma * np.exp(shift[:, 1]))
    assert_allclose(actual['z100_mean'], expected, atol=1e-12)

    first, stop, samples = next(provider.iter_return_blocks(shift, 2))
    assert (first, stop) == (0, 2)
    assert_allclose(samples, provider.mu + shift[:, 0]
                    + provider.scale * np.exp(shift[:, 1]), atol=1e-12)
    before = np.cov(provider.mu, rowvar=False)
    after = np.cov(provider.mu + shift[:, 0], rowvar=False)
    assert_allclose(after, before, atol=1e-12)


def test_shared_draw_reload_preserves_joint_summaries(tmp_path):
    provider = make_provider(tmp_path)
    reopened = MQSummaryProvider.from_saved(
        provider.fit, provider.model, provider.covariance,
        provider.regions, tmp_path)
    shift = np.array([[.2, -.02], [-.1, .03]])

    expected = provider.summarize(shift)
    actual = reopened.summarize(shift)
    for name in ['mu_mean', 'eta_mean', 'z100_mean', 'station_upper',
                 'regional_samples', 'regional_mean', 'regional_quantiles']:
        assert_allclose(actual[name], expected[name], atol=0.)

    with pytest.raises(ValueError, match='shape'):
        reopened.summarize(np.zeros(2))
