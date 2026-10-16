"""Disk-backed posterior draws and bounded-memory field postprocessing."""
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from .likelihood import return_level

ARRAY_NAMES = ("theta", "log_posterior", "accepted", "accept_probability",
               "log_acceptance_ratio", "invalid_proposal", "hyper_samples",
               "xi_samples")


class MCMCResult:

    def __init__(self, arrays, metadata, final_theta=None, output=None):
        for name in (*ARRAY_NAMES, *metadata.get("extra_array_names", ())):
            setattr(self, name, arrays[name])
        self.metadata = metadata
        self.final_theta = final_theta
        self.output = Path(output) if output is not None else None

    @property
    def chains(self):
        return self.theta.shape[0]

    @property
    def samples(self):
        return self.theta.shape[1]

    @property
    def hyperparameters(self):
        names = ("rho_mu", "tau_mu", "rho_logsigma", "tau_logsigma")
        return {
            name: self.hyper_samples[..., k]
            for k, name in enumerate(names)
        }

    def summary(self):
        lines = [
            f"lrsol-asis-gev: {self.chains} chains x {self.samples} retained "
            "draws",
            f"Reference frozen: {self.metadata['reference_frozen']}"
        ]
        acceptance = np.mean(self.accepted, axis=1)
        for i, name in enumerate(self.metadata["acceptance_blocks"]):
            lines.append(f"{name} acceptance by chain: {acceptance[:, i]}")
        lines.append(
            f"Invalid proposal fraction: {np.mean(self.invalid_proposal):.4f}")
        for name, values in self.hyperparameters.items():
            lines.append(
                f"{name}: mean={values.mean():.6g}, "
                f"SD={values.std(ddof=1):.6g}"
            )
        lines.append(f"Shape xi: mean={self.xi_samples.mean():.6g}")
        if "timing" in self.metadata:
            lines.append(
                f"Batched sampling time: "
                f"{self.metadata['timing']['sampling_wall_s']:.3f} s"
            )
        lines.append( "Run diagnostics() to assess convergence." )
        return "\n".join(lines)

    def _check_model(self, model):
        if model.fingerprint != self.metadata["model_fingerprint"]:
            raise ValueError(
                "Model or data do not match these posterior draws"
            )

    def iter_predictors(self, model, points=None, *, on_mesh=False,
                        batch_size=128):
        """Yield predictor batches in flattened chain/draw order.

        No thinning is applied. This avoids materializing all station fields
        for all 100,000 draws of a standard five-chain run.
        """
        self._check_model(model)
        if batch_size < 1 or (on_mesh and points is not None):
            raise ValueError(
                "Use batch_size > 0 and choose either points or on_mesh"
            )
        if on_mesh:

            def predict(q):
                f = model.mesh_fields(q)
                return f[0], f[1], model.shape(q)
        elif points is None:
            predict = model.predictors
        else:
            interp = model.mesh.interpolation(points)
            ids, w = jnp.asarray(interp.vertices), jnp.asarray(interp.weights)

            def predict(q):
                f = model.coefficients(q)
                v = (jnp.sum(f[:, ids] * w[None, :, :], axis=-1)
                     + model.intercept_values(q)[:, None])
                return v[0], v[1], model.shape(q)

        batch_predict = jax.jit(jax.vmap(predict))
        flat = self.theta.reshape(-1, model.dim)
        for first in range(0, len(flat), batch_size):
            stop = min(first + batch_size, len(flat))
            mu, eta, xi = batch_predict(
                jnp.asarray(np.asarray(flat[first:stop])))
            yield first, stop, np.asarray(mu), np.asarray(eta), np.asarray(xi)

    def field_summary(self, model, points=None, *, on_mesh=False,
                      return_periods=(10, 20, 50, 100), batch_size=128):
        """Posterior means and SDs using stable streaming moments, all draws.

        sigma_mean is E[exp(log_sigma)|y], NOT exp(E[log_sigma|y]). Return
        levels are computed draw by draw. Reported SDs are posterior spread,
        not Monte Carlo standard errors or credible-interval half widths.
        """
        periods = tuple(float(T) for T in return_periods)
        if any(not np.isfinite(T) or T <= 1 for T in periods):
            raise ValueError("All return periods must be finite and >1")
        moments = {}
        count = 0
        for first, stop, mu, eta, xi in self.iter_predictors(
                model, points, on_mesh=on_mesh, batch_size=batch_size):
            values = {"mu": mu, "logsigma": eta, "sigma": np.exp(eta)}
            for T in periods:
                values[f"z{T:g}"] = return_level(mu, eta, xi[:, None], T)
            length = stop - first
            for name, a in values.items():
                if not np.isfinite(a).all():
                    raise FloatingPointError(
                        f"Nonfinite posterior field functional {name}"
                    )
                batch_mean = np.mean(a, axis=0)
                batch_m2 = np.sum((a - batch_mean)**2, axis=0)
                if count == 0:
                    moments[name] = (batch_mean, batch_m2)
                else:
                    mean, m2 = moments[name]
                    delta = batch_mean - mean
                    moments[name] = (mean + delta * length /
                                     (count + length), m2 + batch_m2
                                     + delta * delta * count * length /
                                     (count + length))
            count += length
        out = {"draws": count}
        for name, (mean, m2) in moments.items():
            out[name + "_mean"] = mean
            out[name + "_sd"] = np.sqrt(
                m2 / (count - 1)) if count > 1 else np.full_like(mean, np.nan)
        return out

    def diagnostics(self, model=None, **kwargs):
        from .diagnostics import diagnostics
        return diagnostics(self, model=model, **kwargs)

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        with np.load(directory / "checkpoint.npz", allow_pickle=False) as ck:
            metadata = json.loads(str(ck["metadata"].item()))
            final = ck["theta"].copy()
        n = metadata["segment_saved_draws"]
        if n < 1:
            raise ValueError(
                "No committed retained draws in this output directory")
        names = (*ARRAY_NAMES, *metadata.get("extra_array_names", ()))
        arrays = {
            name: np.load(directory / (name + ".npy"), mmap_mode="r",
                          allow_pickle=False)[:, :n]
            for name in names
        }
        # The final run metadata has completed timing; the checkpoint is the
        # authority for the number of committed draws after an interruption.
        path = directory / "metadata.json"
        if path.exists():
            latest = json.loads(path.read_text())
            if latest.get("segment_saved_draws") == n:
                metadata = latest
        return cls(arrays, metadata, final, directory)
