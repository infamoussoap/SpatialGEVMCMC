"""Mass-lumped alpha=2, nu=1 Matérn SPDE with a full, fixed modal basis.

No spectral modes are truncated. A single eigendecomposition of the FIXED
mesh removes parameter-dependent factorizations from all MCMC gradients.
The modal transform reproduces Q=a^2 K M^-1 K, K=kappa^2 M+G, to round-off.
"""
import math
import time
import jax.numpy as jnp
import numpy as np
import scipy.linalg as la
import scipy.sparse as ss
from scipy.sparse.csgraph import connected_components


def assemble_fem(mesh):
    """Return lumped masses and P1 stiffness with natural boundaries."""
    t = mesh.triangles
    p = mesh.vertices[t]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    twice_area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    area = twice_area / 2
    grad = np.stack(
        (np.stack((p[:, 1, 1] - p[:, 2, 1], p[:, 2, 0] - p[:, 1, 0]), axis=1),
         np.stack((p[:, 2, 1] - p[:, 0, 1], p[:, 0, 0] - p[:, 2, 0]), axis=1),
         np.stack((p[:, 0, 1] - p[:, 1, 1], p[:, 1, 0] - p[:, 0, 0]), axis=1)),
        axis=1)
    grad /= twice_area[:, None, None]
    local = area[:, None, None] * np.einsum("tik,tjk->tij", grad, grad)
    rows = np.broadcast_to(t[:, :, None], local.shape)
    cols = np.broadcast_to(t[:, None, :], local.shape)
    G = ss.coo_matrix((local.ravel(), (rows.ravel(), cols.ravel())),
                      shape=(mesh.n_vertices, mesh.n_vertices)).tocsr()
    G = (G + G.T) * 0.5
    mass = np.bincount(t.ravel(), weights=np.repeat(area / 3, 3),
                       minlength=mesh.n_vertices)
    return mass, G.tocsr()


class SpectralSPDE:
    """Exact finite-dimensional square root for variable range and field SD.

    tau denotes the infinite-domain continuum marginal SD. Nodal variances
    retain finite-domain boundary effects.
    The full modal matrix needs O(M^3) setup and O(M^2) storage.
    This backend is aimed at hundreds to a few thousand mesh vertices.
    """

    def __init__(self, mesh):
        started = time.perf_counter()
        self.mesh = mesh
        self.mass, self.stiffness = assemble_fem(mesh)
        invroot = 1 / np.sqrt(self.mass)
        S = self.stiffness.toarray() * invroot[:, None] * invroot[None, :]
        eig, U = la.eigh((S + S.T) * 0.5, driver="evd", check_finite=True)
        t = mesh.triangles
        edges = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]))
        graph = ss.coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=S.shape)
        components = connected_components(graph, directed=False,
                                          return_labels=False)
        scale = max(float(np.max(abs(eig))), np.finfo(float).tiny)
        if eig.min() < -1e-10 * scale:
            raise ValueError("Stiffness has a materially negative eigenvalue")
        if np.max(abs(eig[:components])) > 1e-9 * scale or np.any(
                eig[components:] <= 0):
            raise ValueError(
                "Cannot resolve Neumann nullspace; check mesh conditioning"
            )
        # Known constant modes, not statistical regularization.
        eig[:components] = 0.0
        self.eigenvalues = eig
        self.modes = invroot[:, None] * U
        self._weighted_transpose = self.modes.T * self.mass[None, :]
        self._modes_jax = jnp.asarray(self.modes)
        with np.errstate(divide="ignore"):
            self._log_eigenvalues = jnp.asarray(np.log(eig))
        self.report = {
            "backend": "full_fixed_modal_basis", "modes": mesh.n_vertices,
            "truncated_modes": 0, "connected_components": int(components),
            "natural_neumann_boundary": True,
            "setup_s": time.perf_counter() - started, "dense_modes_bytes": int(
                self.modes.nbytes), "nu": 1.0, "alpha": 2.0,
            "amplitude_convention": "infinite_domain_continuum_marginal_sd"
        }

    def amplitudes(self, log_rho, log_tau):
        log_kappa = 0.5 * math.log(8.0) - log_rho
        log_denom = jnp.logaddexp(2 * log_kappa, self._log_eigenvalues)
        return jnp.exp(0.5 * math.log(4 * math.pi) + log_tau + log_kappa
                       - log_denom)

    def field(self, z, log_rho, log_tau):
        return self._modes_jax @ (self.amplitudes(log_rho, log_tau) * z)

    def innovations(self, field, log_rho, log_tau):
        a = np.asarray(self.amplitudes(log_rho, log_tau))
        return (self._weighted_transpose @ np.asarray(field)) / a

    def precision(self, rho, tau):
        if not np.isfinite([rho, tau]).all() or rho <= 0 or tau <= 0:
            raise ValueError("rho and tau must be finite and positive")
        kappa = np.sqrt(8.0) / rho
        spde_scale = 1 / (np.sqrt(4 * np.pi) * kappa * tau)
        K = kappa * kappa * ss.diags(self.mass) + self.stiffness
        return (spde_scale**2 * (K @ ss.diags(1 / self.mass) @ K)).tocsr()

    def covariance_factor(self, rho, tau):
        return self.modes * np.asarray(
            self.amplitudes(np.log(rho), np.log(tau)))[None, :]

    def prior_sd(self, rho, tau, interpolation=None):
        F = self.covariance_factor(rho, tau)
        if interpolation is not None:
            F = interpolation.matrix() @ F
        return np.sqrt(np.sum(F * F, axis=1))
