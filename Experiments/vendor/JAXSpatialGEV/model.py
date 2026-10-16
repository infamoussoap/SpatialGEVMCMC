"""The spatial GEV posterior with sparse FEM field precisions."""
import math
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as ss

from lrsol_asis_gev.likelihood import gev_logpdf
from .sparse import SparseFactor


class CenteredGEV:
    """The lrsol_asis_gev posterior in centered nodal field coordinates.

    Fixed intercepts and an inferred common tanh-linked shape are supported.
    The shared model supplies observations, P1 interpolation, mass-lumped
    alpha=2 FEM operators, and normalized PC priors. Every field mode is kept.

    Parameters
    ----------
    model : lrsol_asis_gev.SpatialGEV
        Model with fixed numeric intercepts and an inferred common shape.
    """

    def __init__(self, model):
        if any(pos is not None for pos in model.beta_positions):
            raise ValueError('This backend requires fixed intercepts')
        if model.shape_position is None:
            raise ValueError('This backend requires an inferred common shape')
        self.source = model
        self.n = model.n_vertices
        self.field_dim = 2 * self.n
        self.B = model.B.tocsr()
        self.mass = ss.diags(model.spde.mass).tocsr()
        self.G = model.spde.stiffness.tocsr()
        self.G2 = (self.G @ ss.diags(1 / model.spde.mass) @ self.G).tocsr()
        self.ids = model.interpolation.vertices
        self.weights = model.interpolation.weights
        self.theta_names = ('log_rho_mu', 'log_tau_mu', 'log_rho_logsigma',
                            'log_tau_logsigma', 'zeta')
        self._build_functions()

    def _build_functions(self):
        model = self.source
        y = jnp.asarray(model.data.values)
        obs = jnp.asarray(model.data.station_index)
        xi = model.xi_config
        offsets = jnp.asarray(model.intercepts)
        ids, weights = jnp.asarray(self.ids), jnp.asarray(self.weights)
        n_stations = model.n_stations
        n = self.n

        def station_parameters(w, theta):
            fields = w.reshape(2, n)
            loc = (jnp.sum(fields[:, ids] * weights[None], axis=2)
                   + offsets[:, None])
            return jnp.column_stack((loc.T, jnp.full(n_stations, theta[4])))

        def local_nll(p, value):
            return -gev_logpdf(value, p[0], p[1],
                               xi.xi_max * jnp.tanh(p[2]))

        def station_values(params):
            values = jax.vmap(local_nll)(params[obs], y)
            return jax.ops.segment_sum(values, obs, n_stations)

        def station_gradient(params):
            values = jax.vmap(jax.grad(local_nll))(params[obs], y)
            return jax.ops.segment_sum(values, obs, n_stations)

        def station_hessian(params):
            values = jax.vmap(jax.hessian(local_nll))(params[obs], y)
            return jax.ops.segment_sum(values, obs, n_stations)

        def hessian_directions(params, directions):
            return jax.vmap(lambda v: jax.jvp(
                station_hessian, (params,), (v,))[1])(directions)

        def prior(theta):
            z = (theta[4] - xi.zeta_prior_mean) / xi.zeta_prior_sd
            return (-model.mu_prior.logpdf_logs(theta[0], theta[1])
                    - model.logsigma_prior.logpdf_logs(theta[2], theta[3])
                    + 0.5 * z**2 + math.log(xi.zeta_prior_sd)
                    + 0.5 * math.log(2 * math.pi))

        self.station_parameters = jax.jit(station_parameters)
        self.station_values = jax.jit(station_values)
        self.station_gradient = jax.jit(station_gradient)
        self.station_hessian = jax.jit(station_hessian)
        self.hessian_directions = jax.jit(hessian_directions)
        self.prior_value_grad = jax.jit(jax.value_and_grad(prior))

    def precisions(self, theta):
        matrices, derivatives, factors = [], [], []
        for first in (0, 2):
            r, t = theta[first:first + 2]
            k2 = 8 * np.exp(-2 * r)
            scale = np.exp(-2 * t) / (4 * np.pi)
            Q = scale * (k2 * self.mass + 2 * self.G + self.G2 / k2)
            derivative_r = 2 * scale * (-k2 * self.mass + self.G2 / k2)
            matrices.append(Q.tocsc())
            derivatives.extend((derivative_r.tocsc(), (-2 * Q).tocsc()))
            factors.append(SparseFactor(Q))
        return matrices, derivatives, factors

    def parameters(self, w, theta):
        return np.asarray(self.station_parameters(w, theta))

    def support_minimum(self, w, theta):
        params = self.parameters(w, theta)
        obs = self.source.data.station_index
        mu, eta = params[obs, :2].T
        xi = self.source.xi_config.xi_max * np.tanh(theta[4])
        return float(np.min(1 + xi * (self.source.data.values - mu)
                            * np.exp(-eta)))

    def conditional_terms(self, w, theta, Q, curvature=True):
        params = self.parameters(w, theta)
        values = np.asarray(self.station_values(params))
        if not np.isfinite(values).all():
            return np.inf, None, None, params
        fields = w.reshape(2, self.n)
        prior_gradient = np.concatenate([A @ field for A, field in
                                         zip(Q, fields)])
        value = values.sum() + 0.5 * np.dot(w, prior_gradient)
        scores = np.asarray(self.station_gradient(params))
        gradient = prior_gradient + np.concatenate(
            [self.B.T @ scores[:, i] for i in range(2)])
        if not curvature:
            return float(value), gradient, None, params
        local = np.asarray(self.station_hessian(params))
        blocks = [[None, None], [None, None]]
        for i in range(2):
            for j in range(2):
                block = self.B.T @ self.B.multiply(local[:, i, j, None])
                blocks[i][j] = block + Q[i] if i == j else block
        H = ss.bmat(blocks, format='csc')
        return float(value), gradient, H, params

    def joint_nll(self, w, theta, prepared=None):
        Q, _, factors = (self.precisions(theta) if prepared is None
                         else prepared)
        value = self.conditional_terms(w, theta, Q, curvature=False)[0]
        return (value - 0.5 * sum(f.logdet for f in factors)
                + self.n * math.log(2 * math.pi)
                + float(self.prior_value_grad(theta)[0]))

    def initial_state(self):
        q = self.source.initial_theta()
        w = np.asarray(self.source.coefficients(q)).ravel()
        theta = np.r_[q[self.source.hyper_slice],
                      q[self.source.shape_position]]
        return w, theta

    def noncentered_state(self, w, theta):
        q = np.zeros(self.source.dim)
        for i in range(2):
            q[i * self.n:(i + 1) * self.n] = self.source.spde.innovations(
                w[i * self.n:(i + 1) * self.n], *theta[2 * i:2 * i + 2])
        q[self.source.hyper_slice] = theta[:4]
        q[self.source.shape_position] = theta[4]
        return q

    def projected_covariance(self, factor):
        """Selected conditional covariance of the two station predictors."""
        ids, weights = self.ids, self.weights
        rows = ids[:, :, None]
        columns = ids[:, None, :]
        products = weights[:, :, None] * weights[:, None, :]
        out = np.empty((len(ids), 2, 2))
        for i in range(2):
            for j in range(2):
                values = factor.entries(rows + i * self.n,
                                        columns + j * self.n)
                out[:, i, j] = np.sum(products * values, axis=(1, 2))
        return out
