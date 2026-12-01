"""Fixed-mesh spatial GEV posterior with sampled Matérn parameters."""
import hashlib
import json
import math
import time
import jax
import jax.numpy as jnp
import numpy as np

from .config import NormalPrior, XiConfig
from .data import ObservationData
from .likelihood import (gev_logpdf, gev_logpdf_extended, gev_scores_extended,
                         local_loglik)
from .mesh import TriMesh
from .priors import PCPrior
from .spde import SpectralSPDE


class SpatialGEV:
    """Spatial GEV with Matérn location and log-scale fields on a fixed mesh.

    Infer both fields, their ranges and standard deviations, and a common
    shape from station block maxima. All mesh innovations are retained.

    Parameters
    ----------
    observations : ObservationData or (N, R) np.ndarray
        Block maxima at N stations over R blocks, with NaN for missing values.
    station_xy : (N, 2) np.ndarray, optional
        Cartesian station coordinates; omit when using ObservationData.
    mesh : TriMesh
        Fixed mesh covering the stations in the same coordinate units.
    mu_prior, logsigma_prior : PCPrior
        Explicit PC priors on each field's range and continuum SD.
    mu_intercept, logsigma_intercept : float or NormalPrior
        Fixed offsets or Normal priors for sampled intercepts.
    xi : XiConfig, optional
        Common shape link and prior, or a fixed shape.
    coordinate_units, response_units : str
        Unit labels recorded with the fit; no conversion is performed.

    q = [z_mu, z_logsigma, optional beta_mu, optional beta_logsigma,
         optional zeta, log_rho_mu, log_tau_mu,
         log_rho_logsigma, log_tau_logsigma]

    The four Matérn hyperparameters are sampled throughout production.
    Spatial forces use explicit GEV scores and the FEM/SPDE adjoint in JAX.
    Centered/reference derivatives and Laplace curvature use autodiff.
    """

    def __init__(self, observations, station_xy=None, mesh=None, *, mu_prior,
                 logsigma_prior, mu_intercept=0.0, logsigma_intercept=0.0,
                 xi=None, coordinate_units="unspecified",
                 response_units="unspecified"):
        started = time.perf_counter()
        if isinstance(observations, ObservationData):
            if station_xy is not None:
                raise ValueError(
                    "station_xy is already provided by ObservationData")
            data = observations
        else:
            if station_xy is None:
                raise ValueError(
                    "station_xy is required for a matrix of observations")
            data = ObservationData.from_matrix(observations, station_xy)
        if not isinstance(mesh, TriMesh):
            raise TypeError("mesh must be a fixed TriMesh")
        if not isinstance(mu_prior, PCPrior) or not isinstance(
                logsigma_prior, PCPrior):
            raise TypeError(
                "Both fields require explicit PCPrior configurations")
        self.data, self.mesh = data, mesh
        self.mu_prior, self.logsigma_prior = mu_prior, logsigma_prior
        self.xi_config = xi or XiConfig()
        self.coordinate_units = str(coordinate_units)
        self.response_units = str(response_units)
        self.intercepts = (mu_intercept, logsigma_intercept)
        for value in self.intercepts:
            if not isinstance(value, NormalPrior) and not (
                    np.isscalar(value) and np.isfinite(value)):
                raise ValueError(
                    "An intercept needs a finite fixed value or NormalPrior"
                )
        self.n_vertices = mesh.n_vertices
        self.n_stations = len(data.station_xy)
        self.interpolation = mesh.interpolation(data.station_xy)
        self.B = self.interpolation.matrix()
        self.spde = SpectralSPDE(mesh)
        n = self.n_vertices
        names = [f"z_mu[{i}]" for i in range(n)]
        names += [f"z_logsigma[{i}]" for i in range(n)]
        self.beta_positions = []
        for label, value in zip(("beta_mu", "beta_logsigma"), self.intercepts):
            if isinstance(value, NormalPrior):
                self.beta_positions.append(len(names))
                names.append(label)
            else:
                self.beta_positions.append(None)
        self.shape_position = None
        if self.xi_config.fixed_xi is None:
            self.shape_position = len(names)
            names.append("zeta")
        self.field_dim = len(names)
        self.hyper_names = ("rho_mu", "tau_mu", "rho_logsigma", "tau_logsigma")
        names.extend("log_" + name for name in self.hyper_names)
        self.parameter_names = tuple(names)
        self.dim = len(names)
        self.hyper_slice = slice(self.field_dim, self.dim)
        self._station_modes = None
        self.spatial_gradient = None
        self._build_functions()
        self.setup_s = time.perf_counter() - started
        self.fingerprint = self._fingerprint()

    def sample(self, **kwargs):
        """Run Laplace-reference split-HMC; see package.mcmc.sample for settings.

        Parameters
        ----------
        **kwargs : dict
            Sampling options such as samples, chains, seed, and output.

        Returns
        -------
        result : MCMCResult
            Posterior draws and sampling statistics.
        """
        from .sampling import sample
        return sample(self, **kwargs)

    def _build_functions(self):
        n = self.n_vertices
        ids = jnp.asarray(self.interpolation.vertices)
        weights = jnp.asarray(self.interpolation.weights)
        y = jnp.asarray(self.data.values)
        obs = jnp.asarray(self.data.station_index)
        modes = self.spde._modes_jax
        xi = self.xi_config
        fixed_zeta = (None if xi.fixed_xi is None else float(
            np.arctanh(xi.fixed_xi / xi.xi_max)))

        def coefficients(q):
            h = q[self.hyper_slice]
            return jnp.stack((self.spde.field(q[:n], h[0], h[1]),
                              self.spde.field(q[n:2 * n], h[2], h[3])))

        def intercepts(q):
            return jnp.stack(
                tuple(q[pos] if pos is not None else jnp.asarray(value) for
                      value, pos in zip(self.intercepts, self.beta_positions)))

        def shape(q):
            zeta = (q[self.shape_position] if self.shape_position is not None
                    else jnp.asarray(fixed_zeta))
            return xi.xi_max * jnp.tanh(zeta)

        def predictors(q):
            fields = coefficients(q)
            loc = jnp.sum(fields[:, ids] * weights[None, :, :],
                          axis=-1) + intercepts(q)[:, None]
            return loc[0], loc[1], shape(q)

        def mesh_fields(q):
            return coefficients(q) + intercepts(q)[:, None]

        def prior(q):
            out = -0.5 * jnp.sum(q[:2 * n]**2) - n * math.log(2 * math.pi)
            for value, pos in zip(self.intercepts, self.beta_positions):
                if pos is not None:
                    out += (-0.5 * ((q[pos] - value.mean) / value.sd)**2
                            - math.log(value.sd) - 0.5 * math.log(2 * math.pi))
            if self.shape_position is not None:
                standardized = ((q[self.shape_position] - xi.zeta_prior_mean)
                                / xi.zeta_prior_sd)
                out += (-0.5 * standardized**2 - math.log(xi.zeta_prior_sd)
                        - 0.5 * math.log(2 * math.pi))
            h = q[self.hyper_slice]
            return (out + self.mu_prior.logpdf_logs(h[0], h[1])
                    + self.logsigma_prior.logpdf_logs(h[2], h[3]))

        def likelihood(q):
            mu, eta, shape_value = predictors(q)
            return jnp.sum(gev_logpdf(y, mu[obs], eta[obs], shape_value))

        def logtarget(q):
            lp = likelihood(q) + prior(q)
            return jnp.where(
                jnp.isfinite(lp) & jnp.all(jnp.isfinite(q)), lp, -jnp.inf)

        def extended(q):
            mu, eta, shape_value = predictors(q)
            return jnp.sum(
                gev_logpdf_extended(y, mu[obs], eta[obs],
                                    shape_value)) + prior(q)

        def spatial_gradient(q):
            mu, eta, shape_value = predictors(q)
            scores = gev_scores_extended(y, mu[obs], eta[obs], shape_value)
            h = q[self.hyper_slice]
            result = jnp.zeros_like(q[:self.field_dim])

            for k in range(2):
                station_score = jax.ops.segment_sum(
                    scores[k], obs, num_segments=self.n_stations)
                nodal_score = jnp.zeros(n, dtype=station_score.dtype)
                nodal_score = nodal_score.at[ids.ravel()].add(
                    (station_score[:, None] * weights).ravel())
                a = self.spde.amplitudes(*h[2 * k:2 * k + 2])
                block = slice(k * n, (k + 1) * n)
                result = result.at[block].set(
                    a * (modes.T @ nodal_score) - q[block])
                pos = self.beta_positions[k]
                if pos is not None:
                    beta = self.intercepts[k]
                    result = result.at[pos].set(
                        station_score.sum()
                        - (q[pos] - beta.mean) / beta.sd**2)

            pos = self.shape_position
            if pos is not None:
                shape_score = (scores[2].sum() * xi.xi_max
                               * (1 - jnp.tanh(q[pos])**2)
                               - (q[pos] - xi.zeta_prior_mean)
                               / xi.zeta_prior_sd**2)
                result = result.at[pos].set(shape_score)
            return result

        def support_valid(q):
            mu, eta, shape_value = predictors(q)
            t = 1 + shape_value * (y - mu[obs]) * jnp.exp(-eta[obs])
            return jnp.all(t > 0) & jnp.all(jnp.isfinite(t)) & jnp.all(
                jnp.isfinite(q))

        def station_curvature(q):
            mu, eta, _ = predictors(q)
            zeta = (q[self.shape_position] if self.shape_position is not None
                    else fixed_zeta)
            params = jnp.stack((mu[obs], eta[obs], jnp.full_like(y, zeta)),
                               axis=1)
            local = jax.vmap(
                jax.hessian(lambda p, yy: -local_loglik(p, yy, xi.xi_max)))(
                    params, y)
            return jax.ops.segment_sum(local, obs,
                                       num_segments=self.n_stations)

        self.coefficients = jax.jit(coefficients)
        self.intercept_values = jax.jit(intercepts)
        self.shape = jax.jit(shape)
        self.predictors = jax.jit(predictors)
        self.mesh_fields = jax.jit(mesh_fields)
        self.logprior = jax.jit(prior)
        self.loglikelihood = jax.jit(likelihood)
        self.logtarget = jax.jit(logtarget)
        self.logtarget_extended = jax.jit(extended)
        self.support_valid = jax.jit(support_valid)
        self.value_and_grad = jax.jit(jax.value_and_grad(extended))
        self.gradient = jax.jit(jax.grad(extended))
        self.spatial_gradient = jax.jit(spatial_gradient)
        self._station_curvature = jax.jit(station_curvature)
        tangents = jnp.asarray(np.eye(self.dim)[self.field_dim:])
        negative_gradient = jax.grad(lambda q: -extended(q))
        self._hyper_hessian_columns = jax.jit(lambda q: jax.vmap(
            lambda e: jax.jvp(negative_gradient, (q, ), (e, ))[1])(tangents).T)

    def initial_theta(self):
        """Supported start with prior-median hyperparameters and broad scale.

        Data values only inform initialization; they do not set priors.
        """
        y, n = self.data.values, self.n_vertices
        center = float(np.median(y))
        scale = max(
            float(np.std(y)) * np.sqrt(6) / np.pi,
            float(np.ptp(y)) / 8,
            abs(center) * 0.01, 1e-3)
        xi = self.xi_config.fixed_xi or 0.0
        scale = max(scale, 2 * abs(xi) * float(np.max(abs(y - center))))
        q = np.zeros(self.dim)
        q[self.hyper_slice] = np.r_[self.mu_prior.median_logs(),
                                    self.logsigma_prior.median_logs()]
        for k, desired in enumerate((center, np.log(scale))):
            pos, value = self.beta_positions[k], self.intercepts[k]
            if pos is not None:
                q[pos] = desired
                intercept = desired
            else:
                intercept = float(value)
            h = q[self.field_dim + 2 * k:self.field_dim + 2 * k + 2]
            q[k * n:(k + 1) * n] = self.spde.innovations(
                np.full(n, desired - intercept), *h)
        # Unknown shape starts at the exactly supported Gumbel case.
        self.validate_theta(q)
        return q

    def validate_theta(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (self.dim, ) or not np.isfinite(q).all():
            raise ValueError(f"theta must be finite with shape ({self.dim},)")
        lp = float(self.logtarget(jnp.asarray(q)))
        if not np.isfinite(lp):
            raise ValueError(
                "theta has zero/nonfinite exact posterior density")
        return lp

    def replace_hyperparameters(self, q, log_h, *, preserve_fields=True):
        out = np.array(q, dtype=float, copy=True)
        log_h = np.asarray(log_h, dtype=float)
        if log_h.shape != (4, ) or not np.isfinite(log_h).all():
            raise ValueError(
                "log_h must contain four finite log hyperparameters")
        old_fields = np.asarray(
            self.coefficients(q)) if preserve_fields else None
        out[self.hyper_slice] = log_h
        if preserve_fields:
            n = self.n_vertices
            for k in range(2):
                out[k * n:(k + 1) * n] = self.spde.innovations(
                    old_fields[k], *log_h[2 * k:2 * k + 2])
        return out

    def hessian(self, q):
        """Exact joint negative Hessian via local 3x3 likelihood curvature.

        The large field block is assembled without an observation-by-D-by-D
        autodiff tensor. Only FOUR Hessian-vector products are required for all
        hyperparameter columns, including their nonlinear transform terms.
        """
        self.validate_theta(q)
        q = np.asarray(q, dtype=float)
        n, d = self.n_vertices, self.dim
        if self._station_modes is None:
            self._station_modes = np.asarray(self.B @ self.spde.modes)
        local = np.asarray(self._station_curvature(jnp.asarray(q)))
        H = np.zeros((d, d))
        H[np.arange(2 * n), np.arange(2 * n)] = 1.0
        designs, indices = [], []
        for k in range(2):
            h = q[self.field_dim + 2 * k:self.field_dim + 2 * k + 2]
            X = (self._station_modes
                 * np.asarray(self.spde.amplitudes(*h))[None, :])
            ii = list(range(k * n, (k + 1) * n))
            pos = self.beta_positions[k]
            if pos is not None:
                X = np.column_stack((X, np.ones(self.n_stations)))
                ii.append(pos)
                H[pos, pos] = 1 / self.intercepts[k].sd**2
            designs.append(X)
            indices.append(np.asarray(ii))
        for k in range(2):
            for ell in range(k, 2):
                a, b = indices[k], indices[ell]
                block = designs[k].T @ (local[:, k, ell, None] * designs[ell])
                H[np.ix_(a, b)] += block
                if ell != k:
                    H[np.ix_(b, a)] += block.T
        s = self.shape_position
        if s is not None:
            H[s,
              s] = local[:, 2, 2].sum() + 1 / self.xi_config.zeta_prior_sd**2
            for k in range(2):
                mixed = designs[k].T @ local[:, k, 2]
                H[indices[k], s] = mixed
                H[s, indices[k]] = mixed
        columns = np.asarray(self._hyper_hessian_columns(jnp.asarray(q)))
        H[:, self.hyper_slice] = columns
        H[self.hyper_slice, :] = columns.T
        H = (H + H.T) / 2
        if not np.isfinite(H).all():
            raise FloatingPointError("Nonfinite reference curvature")
        return H

    def predict(self, q, points=None):
        q = np.asarray(q, dtype=float)
        if q.shape != (self.dim, ) or not np.isfinite(q).all():
            raise ValueError("Invalid theta for prediction")
        if points is None:
            mu, eta, xi = self.predictors(jnp.asarray(q))
            return np.asarray(mu), np.asarray(eta), float(xi)
        interp = self.mesh.interpolation(points)
        fields = interp.apply(np.asarray(self.coefficients(q))) + np.asarray(
            self.intercept_values(q))[:, None]
        return fields[0], fields[1], float(self.shape(q))

    def hyperparameters(self, q):
        h = np.exp(np.asarray(q)[..., self.hyper_slice])
        return {name: h[..., i] for i, name in enumerate(self.hyper_names)}

    def configuration(self):

        def mean_config(value):
            return {"normal_prior": value.to_dict()} if isinstance(
                value, NormalPrior) else {"fixed": float(value)}

        return {
            "mu_prior": self.mu_prior.to_dict(),
            "logsigma_prior": self.logsigma_prior.to_dict(),
            "mu_intercept": mean_config(
                self.intercepts[0]), "logsigma_intercept": mean_config(
                    self.intercepts[1]), "xi": self.xi_config.to_dict(),
            "coordinate_units": self.coordinate_units,
            "response_units": self.response_units, "dimension": self.dim,
            "parameter_names": list(self.parameter_names),
            "mesh_vertices": self.n_vertices, "mesh_triangles": len(
                self.mesh.triangles), "mesh_coordinate_bounds": {
                    "min": self.mesh.vertices.min(axis=0).tolist(),
                    "max": self.mesh.vertices.max(axis=0).tolist()
                }, "data_audit": self.data.audit(), "spde": self.spde.report,
            "conditional_independence": "maxima given spatial parameters"
        }

    def _fingerprint(self):
        config = self.configuration()
        config["spde"] = {
            k: v
            for k, v in config["spde"].items() if not k.endswith("_s")
        }
        digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
        for value in (self.mesh.vertices, self.mesh.triangles,
                      self.data.values, self.data.station_index,
                      self.data.station_xy, self.spde.modes,
                      self.spde.eigenvalues):
            a = np.ascontiguousarray(value)
            digest.update(str((a.dtype.str, a.shape)).encode())
            digest.update(a.tobytes())
        return digest.hexdigest()
