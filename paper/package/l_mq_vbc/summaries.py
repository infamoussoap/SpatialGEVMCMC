"""MQ-only, paired posterior summaries for adaptive VBC-2 selection."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from package._shared.summaries import return_coefficient
from .moments import gaussian_return_mean, station_fields


class MQSummaryProvider:
    """Summarize mean shifts using one fixed set of joint MQ draws.

    Station return samples reside in memory-mapped arrays. Quantiles are
    calculated in station blocks, while regional samples preserve the spatial
    dependence of every joint draw. Rank-selection normalizers and exact means
    depend exclusively on MQ, without an MCMC reference.

    Parameters
    ----------
    fit : package.l_mq.laplace.LaplaceResult
        Gaussian MQ approximation, including its hyperparameter sensitivity.
    model : package.mcmc.SpatialGEV
        Sparse station projection and fixed field intercepts.
    covariance : (N, 2, 2) np.ndarray
        Conditional station covariance of location and log scale.
    regions : mapping
        Ordered names and boolean station membership masks.
    folder : str or pathlib.Path
        Directory for the shared draw files and MQ normalizers.
    draws : int
        Number of common joint MQ samples.
    seed : int
        Seed passed to the MQ joint sampler.
    station_batch : int
        Number of station columns processed together for quantiles.
    batch_size : int
        MQ sampler batch size; recorded because it affects its RNG stream.
    max_prediction_shift : float
        Largest absolute predicted log-scale increment considered reliable.
    """

    def __init__(self, fit, model, covariance, regions, folder, draws=20000,
                 seed=0, station_batch=64, batch_size=128,
                 max_prediction_shift=2.0):
        self.fit = fit
        self.model = model
        self.covariance = np.asarray(covariance, dtype=float)
        self.folder = Path(folder)
        self.draws = int(draws)
        self.seed = int(seed)
        self.station_batch = int(station_batch)
        self.batch_size = int(batch_size)
        self.max_prediction_shift = float(max_prediction_shift)

        self.regions = OrderedDict((name, np.asarray(mask, dtype=bool).copy())
                                   for name, mask in regions.items())
        self.region_names = list(self.regions)
        self.mu = None
        self.scale = None
        self.xi = None
        self.theta = None

        self.base_mu = None
        self.base_eta = None
        self.gamma = None
        self.mu_sd = None
        self.eta_sd = None
        self.station_return_sd = None
        self.regional_sd = None
        self.mq_summary = None
        self.prepare_s = None
        self.reload_s = None

        self._region_weights = None
        self._prepared = False
        self._cache = OrderedDict()
        self._cache_size = 16

        self._validate_inputs()

    def _validate_inputs(self):
        n = self.model.n_stations
        if self.draws < 2 or self.station_batch < 1 or self.batch_size < 1:
            raise ValueError('Draw and batch counts must be positive')
        if self.covariance.shape != (n, 2, 2):
            raise ValueError('Conditional covariance must have shape (N,2,2)')
        if not np.isfinite(self.covariance).all():
            raise ValueError('Conditional covariance must be finite')
        if not self.regions:
            raise ValueError('At least one predefined region is required')
        if (not np.isfinite(self.max_prediction_shift)
                or self.max_prediction_shift <= 0):
            raise ValueError('Prediction limit must be finite and positive')

        weights = []
        for name, mask in self.regions.items():
            if mask.shape != (n,) or not mask.any():
                raise ValueError(f'Region {name!r} must contain stations')
            weights.append(mask.astype(float) / mask.sum())

        self._region_weights = np.column_stack(weights)

    def prepare(self):
        """Generate shared MQ draws, exact means, and MQ SD normalizers.

        Returns
        -------
        self : MQSummaryProvider
            Prepared provider. Repeated calls on this object reuse its draws.
        """
        if self._prepared:
            return self

        started = time.perf_counter()
        self._prepare_exact_means()
        self._prepare_draws()
        self.mq_summary = self._summarize(
            np.zeros((self.model.n_stations, 2)))
        self._require_positive(self.station_return_sd, 'Station return SD')
        self._require_positive(self.regional_sd, 'Regional return SD')
        self._prepared = True

        key = self._shift_key(self.mq_summary['shift'])
        self._cache[key] = self.mq_summary
        self.prepare_s = time.perf_counter() - started
        np.savez(self.folder / 'mq_normalizers.npz', mu_sd=self.mu_sd,
                 eta_sd=self.eta_sd,
                 station_return_sd=self.station_return_sd,
                 regional_sd=self.regional_sd, base_mu=self.base_mu,
                 base_eta=self.base_eta, gamma=self.gamma,
                 region_names=np.asarray(self.region_names),
                 region_masks=np.stack(list(self.regions.values())))

        configuration = dict(draws=self.draws, seed=self.seed,
                             batch_size=self.batch_size,
                             station_batch=self.station_batch,
                             n_vertices=self.model.n_vertices,
                             regions=self.region_names,
                             quantile_method='inverted_cdf',
                             max_prediction_shift=self.max_prediction_shift,
                             prepare_s=self.prepare_s)
        (self.folder / 'configuration.json').write_text(
            json.dumps(configuration, indent=2, allow_nan=False) + '\n')

        return self

    @classmethod
    def from_saved(cls, fit, model, covariance, regions, folder):
        """Reopen common MQ draws without resampling.

        Parameters
        ----------
        fit, model, covariance, regions, folder
            Same arguments as the constructor, matching the saved MQ fit and
            predefined regions. Region order and membership are verified.

        Returns
        -------
        provider : MQSummaryProvider
            Prepared provider with read-only draw memmaps. Baseline paired
            summaries are recomputed from these existing samples.
        """
        started = time.perf_counter()
        folder = Path(folder)
        config = json.loads((folder / 'configuration.json').read_text())
        if config.get('quantile_method') != 'inverted_cdf':
            raise ValueError('Saved MQ quantile convention is incompatible')

        provider = cls(fit, model, covariance, regions, folder,
                       draws=config['draws'], seed=config['seed'],
                       station_batch=config['station_batch'],
                       batch_size=config['batch_size'],
                       max_prediction_shift=config.get('max_prediction_shift',
                                                         2.0))
        if (config['regions'] != provider.region_names
                or config['n_vertices'] != model.n_vertices):
            raise ValueError('Saved MQ model or regions do not match')

        provider._prepare_exact_means()
        with np.load(folder / 'mq_normalizers.npz') as saved:
            masks = np.stack(list(provider.regions.values()))
            if not np.array_equal(saved['region_masks'], masks):
                raise ValueError('Saved MQ region membership does not match')
            for name in ('base_mu', 'base_eta', 'eta_sd', 'gamma'):
                if not np.allclose(saved[name], getattr(provider, name),
                                   rtol=1e-12, atol=1e-12):
                    raise ValueError('Saved MQ fit does not match backend')

            if 'mu_sd' in saved and not np.allclose(
                    saved['mu_sd'], provider.mu_sd, rtol=1e-12, atol=1e-12):
                raise ValueError('Saved MQ location SD does not match backend')

            provider.station_return_sd = saved['station_return_sd'].copy()
            provider.regional_sd = saved['regional_sd'].copy()
        cls._require_positive(provider.station_return_sd, 'Station return SD')
        cls._require_positive(provider.regional_sd, 'Regional return SD')
        if (provider.station_return_sd.shape != (model.n_stations,)
                or provider.regional_sd.shape != (len(provider.regions),)):
            raise ValueError('Saved MQ normalizer shapes do not match')

        shapes = dict(mu=(provider.draws, model.n_stations),
                      scale=(provider.draws, model.n_stations),
                      theta=(provider.draws, 5), xi=(provider.draws,))
        for name, shape in shapes.items():
            values = np.load(folder / f'{name}.npy', mmap_mode='r')
            if values.shape != shape or values.dtype != np.float64:
                raise ValueError('Saved MQ draw shape or dtype does not match')
            setattr(provider, name, values)

        provider.mq_summary = provider._summarize(
            np.zeros((model.n_stations, 2)))
        provider._prepared = True
        key = provider._shift_key(provider.mq_summary['shift'])
        provider._cache[key] = provider.mq_summary
        provider.prepare_s = config.get('prepare_s', 0.)
        provider.reload_s = time.perf_counter() - started

        return provider

    @staticmethod
    def _require_positive(values, label):
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f'{label} must be finite and strictly positive')

    def _prepare_exact_means(self):
        model, fit = self.model, self.fit
        mu, eta = station_fields(model, fit.field_mean[None])
        self.base_mu, self.base_eta = mu[0], eta[0]
        mu_sensitivity = model.B @ fit.sensitivity[:model.n_vertices]
        mu_variance = (
            self.covariance[:, 0, 0]
            + np.einsum('ij,jk,ik->i', mu_sensitivity, fit.theta_covariance,
                        mu_sensitivity))
        self._require_positive(mu_variance, 'Marginal location variance')
        self.mu_sd = np.sqrt(mu_variance)
        sensitivity = model.B @ fit.sensitivity[model.n_vertices:]
        eta_variance = (
            self.covariance[:, 1, 1]
            + np.einsum('ij,jk,ik->i', sensitivity, fit.theta_covariance,
                        sensitivity))
        self._require_positive(eta_variance, 'Marginal log-scale variance')
        self.eta_sd = np.sqrt(eta_variance)

        cross = sensitivity @ fit.theta_covariance[:, 4]
        unshifted = gaussian_return_mean(
            self.base_mu, self.base_eta, eta_variance, fit.theta_mean[4],
            fit.theta_covariance[4, 4], cross,
            xi_max=model.xi_config.xi_max)
        self.gamma = unshifted - self.base_mu
        self._require_positive(self.gamma, 'Tilted return moment')

    def _prepare_draws(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        paths = [self.folder / f'{name}.npy'
                 for name in ('mu', 'scale', 'theta', 'xi')]
        if any(path.exists() for path in paths):
            raise FileExistsError('Shared MQ draw files already exist')

        n = self.model.n_stations
        self.mu = np.lib.format.open_memmap(paths[0], mode='w+', dtype=float,
                                           shape=(self.draws, n))
        self.scale = np.lib.format.open_memmap(
            paths[1], mode='w+', dtype=float, shape=(self.draws, n))
        self.theta = np.lib.format.open_memmap(
            paths[2], mode='w+', dtype=float, shape=(self.draws, 5))
        self.xi = np.lib.format.open_memmap(paths[3], mode='w+', dtype=float,
                                           shape=(self.draws,))

        first = 0
        for fields, theta in self.fit.draw(self.draws, seed=self.seed,
                                           batch_size=self.batch_size):
            theta = np.asarray(theta, dtype=float)
            mu, eta = station_fields(self.model, np.asarray(fields))
            stop = first + len(theta)
            if (theta.shape != (len(mu), 5) or mu.shape != eta.shape
                    or mu.shape[1:] != (n,) or stop > self.draws):
                raise ValueError('MQ sampler produced inconsistent shapes')

            xi = self.model.xi_config.xi_max * np.tanh(theta[:, 4])
            with np.errstate(over='raise', invalid='raise'):
                scale = return_coefficient(xi, 100)[:, None] * np.exp(eta)
            if not np.isfinite(mu).all() or not np.isfinite(scale).all():
                raise ValueError('MQ draws contain nonfinite return levels')

            self.mu[first:stop] = mu
            self.scale[first:stop] = scale
            self.theta[first:stop] = theta
            self.xi[first:stop] = xi
            first = stop

        if first != self.draws:
            raise ValueError('MQ sampler produced the wrong number of draws')
        for array in (self.mu, self.scale, self.theta, self.xi):
            array.flush()

    def _validate_shift(self, shift):
        shift = np.asarray(shift, dtype=float)
        if (shift.shape != (self.model.n_stations, 2)
                or not np.isfinite(shift).all()):
            raise ValueError('Station shift must have finite shape (N,2)')

        return shift

    @staticmethod
    def _shift_key(shift):
        return hashlib.sha256(np.ascontiguousarray(shift).tobytes()).digest()

    def iter_return_blocks(self, shift, block_size=None):
        """Yield station blocks of common-draw, shifted return samples.

        Parameters
        ----------
        shift : (N, 2) np.ndarray
            Station location and log-scale mean shifts, in that order.
        block_size : int or None
            Station columns per yielded block; defaults to station_batch.

        Yields
        ------
        first, stop, values : int, int, (draws, stop-first) np.ndarray
            Half-open station indices and their joint return samples.
        """
        if self.mu is None or self.scale is None:
            raise RuntimeError('Call prepare before requesting return draws')

        shift = self._validate_shift(shift)
        block_size = self.station_batch if block_size is None else block_size
        if int(block_size) < 1:
            raise ValueError('Block size must be positive')

        for first in range(0, self.model.n_stations, int(block_size)):
            stop = min(self.model.n_stations, first + int(block_size))
            with np.errstate(over='raise', invalid='raise'):
                values = (np.asarray(self.mu[:, first:stop])
                          + shift[first:stop, 0]
                          + self.scale[:, first:stop]
                          * np.exp(shift[first:stop, 1]))
            if not np.isfinite(values).all():
                raise ValueError('Shifted return draws are nonfinite')

            yield first, stop, values

    def _summarize(self, shift):
        started = time.perf_counter()
        n = self.model.n_stations
        station_upper = np.empty(n)
        regional_samples = np.zeros((self.draws, len(self.region_names)))
        baseline = self.station_return_sd is None
        if baseline:
            self.station_return_sd = np.empty(n)

        for first, stop, values in self.iter_return_blocks(shift):
            station_upper[first:stop] = np.quantile(
                values, .975, axis=0, method='inverted_cdf')
            regional_samples += values @ self._region_weights[first:stop]
            if baseline:
                self.station_return_sd[first:stop] = values.std(axis=0,
                                                               ddof=1)

        if baseline:
            self.regional_sd = regional_samples.std(axis=0, ddof=1)
        regional_quantiles = np.quantile(
            regional_samples, [.025, .975], axis=0,
            method='inverted_cdf').T
        with np.errstate(over='raise', invalid='raise'):
            z100_mean = (self.base_mu + shift[:, 0]
                         + self.gamma * np.exp(shift[:, 1]))
        if not np.isfinite(z100_mean).all():
            raise ValueError('Shifted exact return means are nonfinite')

        return dict(shift=shift.copy(), mu_mean=self.base_mu + shift[:, 0],
                    eta_mean=self.base_eta + shift[:, 1],
                    z100_mean=z100_mean,
                    regional_mean=z100_mean @ self._region_weights,
                    regional_samples=regional_samples,
                    regional_quantiles=regional_quantiles,
                    station_upper=station_upper,
                    summary_s=time.perf_counter() - started)

    def summarize(self, shift):
        """Return exact means and paired-draw credible endpoints.

        Parameters
        ----------
        shift : (N, 2) np.ndarray
            Location and log-scale mean corrections at the stations.

        Returns
        -------
        summary : dict
            Station and regional means, station upper endpoints, regional
            joint samples and endpoints. Region order is region_names.
        """
        if not self._prepared:
            raise RuntimeError('Call prepare before requesting summaries')

        shift = self._validate_shift(shift)
        key = self._shift_key(shift)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        summary = self._summarize(shift)
        self._cache[key] = summary
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

        return summary

    def compare(self, old_shift, new_shift, predicted=False):
        """Compare two shifts in fixed MQ posterior SD units.

        A predicted increment above max_prediction_shift is marked unreliable
        before applying the exponential return transformation. An unreliable
        comparison contains None for unavailable return metrics and cannot be
        used to certify rank convergence.

        Parameters
        ----------
        old_shift, new_shift : (N, 2) np.ndarray
            Current and proposed joint station mean corrections.
        predicted : bool
            Whether the new shift is an unverified diagonal-Newton proposal.

        Returns
        -------
        metrics : dict
            Joint-field convergence metrics, maxima, and signed
            per-region mean and paired endpoint changes.
        """
        if not self._prepared:
            raise RuntimeError('Call prepare before comparing shifts')

        result = dict(reliable=False, predicted=bool(predicted),
                      mu_rms=None, mu_q95=None, mu_max=None,
                      eta_rms=None, eta_q95=None, eta_max=None,
                      regional_mean_max=None, regional_quantile_max=None,
                      station_upper_q95=None, regional_changes=None,
                      diagnostic=None)
        try:
            old_shift = self._validate_shift(old_shift)
            new_shift = self._validate_shift(new_shift)
        except ValueError as error:
            result['diagnostic'] = str(error)
            return result

        with np.errstate(over='ignore', invalid='ignore'):
            increment = new_shift - old_shift
            standardized = increment / np.column_stack((self.mu_sd,
                                                         self.eta_sd))
        if not np.isfinite(standardized).all():
            result['diagnostic'] = 'Nonfinite standardized joint mean change'
            return result

        for field, name in enumerate(('mu', 'eta')):
            values = standardized[:, field]
            maximum = abs(values).max()
            rms = (maximum * np.sqrt(np.mean((values / maximum)**2))
                   if maximum else 0.)
            result[name + '_rms'] = float(rms)
            result[name + '_q95'] = float(np.quantile(
                abs(values), .95, method='inverted_cdf'))
            result[name + '_max'] = float(maximum)

        if (predicted and abs(increment[:, 1]).max()
                > self.max_prediction_shift):
            result['diagnostic'] = 'Diagonal proposal exceeds log-scale limit'
            return result

        try:
            old = self.summarize(old_shift)
            new = self.summarize(new_shift)
        except (ValueError, FloatingPointError, OverflowError) as error:
            result['diagnostic'] = str(error)
            return result

        mean_change = new['regional_mean'] - old['regional_mean']
        quantile_change = (new['regional_quantiles']
                           - old['regional_quantiles'])
        station_change = (new['station_upper'] - old['station_upper'])
        with np.errstate(over='ignore', invalid='ignore'):
            standardized_mean = mean_change / self.regional_sd
            standardized_quantile = (quantile_change
                                      / self.regional_sd[:, None])
            standardized_station = station_change / self.station_return_sd
        if not all(np.isfinite(value).all() for value in
                   (standardized_mean, standardized_quantile,
                    standardized_station)):
            result['diagnostic'] = 'Nonfinite standardized return change'
            return result

        regional_changes = OrderedDict()
        for index, name in enumerate(self.region_names):
            regional_changes[name] = dict(
                exact_mean=float(mean_change[index]),
                standardized_mean=float(standardized_mean[index]),
                lower_endpoint=float(quantile_change[index, 0]),
                upper_endpoint=float(quantile_change[index, 1]),
                standardized_lower=float(standardized_quantile[index, 0]),
                standardized_upper=float(standardized_quantile[index, 1]))

        result.update(
            reliable=True,
            regional_mean_max=float(abs(standardized_mean).max()),
            regional_quantile_max=float(abs(standardized_quantile).max()),
            station_upper_q95=float(np.quantile(abs(standardized_station),
                                                .95,
                                                method='inverted_cdf')),
            regional_changes=regional_changes)

        return result
