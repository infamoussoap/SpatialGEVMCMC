"""Finite ASIS warmup, frozen sampling, output, and continuation."""
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
import time
import jax
import jax.numpy as jnp
import numpy as np
import scipy

from .config import FiniteAdaptationConfig, LaplaceConfig, LRSOLConfig, integer
from .kernel import initialize_dual_averaging
from .reference import GaussianReference
from .result import MCMCResult, ARRAY_NAMES


def _json_write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def _save_reference(path, reference):
    if hasattr(reference, "save"):
        reference.save(path)
        return
    np.savez_compressed(path, center=reference.center,
                        precision_cholesky=reference.precision_cholesky,
                        covariance_factor=reference.covariance_factor)


def _checkpoint(path, q, lp, keys, angles, reference, metadata):
    """Small atomic state checkpoint; the immutable reference is saved once.

    Keep frozen_reference.npz beside checkpoint.npz when moving a run.
    """
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-",
                                     suffix=".npz", delete=False) as f:
        name = f.name
        try:
            np.savez_compressed(
                f, theta=np.asarray(q), logposterior=np.asarray(lp),
                keys=np.asarray(keys), angles=np.asarray(angles),
                metadata=np.asarray(json.dumps(metadata, allow_nan=False)))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            os.unlink(name)
            raise
    os.replace(name, path)


class _BlockedSampler:
    """Run management for the median-reference blocked ASIS sampler."""

    def __init__(self, model, *, lrsol=None, adaptation=None, laplace=None,
                 reference=None):
        self.model = model
        self.config = lrsol or LRSOLConfig()
        self.adaptation = adaptation or FiniteAdaptationConfig()
        self.laplace = laplace or LaplaceConfig()
        if reference is not None and len(reference.center) != model.dim:
            raise ValueError("Supplied reference has the wrong dimension")
        self.reference = reference
        self.initialization_report = None
        self.adaptation_history = []
        self._compiled = {}
        self._compile_s = 0.0
        self.last_result = None
        self.final_keys = None

    @property
    def kernel_fingerprint(self):
        settings = json.dumps(self.kernel_configuration(), sort_keys=True)
        return hashlib.sha256(settings.encode()).hexdigest()

    def _extra_array_shapes(self, chains, samples):
        return {}

    def _reference_metadata(self, reference):
        return {}

    def _adaptation_configuration(self):
        return self.adaptation.to_dict()

    def _reset_adaptation(self, state):
        return (*state[:4], initialize_dual_averaging(state[3]))

    def _load_reference(self, path):
        with np.load(path, allow_pickle=False) as r:
            return GaussianReference(r["center"], r["precision_cholesky"],
                                     r["covariance_factor"])

    def _execute(self, state, reference, length, adapt):
        args = (*state, jnp.asarray(reference.center),
                jnp.asarray(reference.precision_cholesky),
                jnp.asarray(reference.covariance_factor), jnp.asarray(adapt))
        signature = (length, tuple(state[0].shape))
        if signature not in self._compiled:
            started = time.perf_counter()
            fun = self._chunk_runner(length)
            self._compiled[signature] = fun.lower(*args).compile()
            self._compile_s += time.perf_counter() - started
        final, output = self._compiled[signature](*args)
        jax.block_until_ready(final[0])
        return final, tuple(np.asarray(x) for x in output)

    def _initial_states(self, reference, chains, seed, initial_states=None):
        seeds = [
            int(s.generate_state(1)[0])
            for s in np.random.SeedSequence(seed).spawn(chains)
        ]
        keys = jnp.stack([jax.random.PRNGKey(s) for s in seeds])
        if initial_states is not None:
            q = np.asarray(initial_states, dtype=float).copy()
            if q.shape != (chains, self.model.dim):
                raise ValueError(
                    "initial_states must have shape (chains, dimension)")
        else:
            q = []
            for s in seeds:
                rng = np.random.default_rng(s)
                for attempt in range(100):
                    jitter = self.laplace.initial_jitter * 0.8**(attempt // 10)
                    proposal = (reference.center + jitter
                                * (reference.covariance_factor
                                   @ rng.normal(size=self.model.dim)))
                    if np.isfinite(
                            float(self.model.logtarget(
                                jnp.asarray(proposal)))):
                        q.append(proposal)
                        break
                else:
                    raise RuntimeError(
                        "Cannot initialize a valid chain; inspect reference"
                    )
            q = np.stack(q)
        lp = np.asarray([self.model.validate_theta(x) for x in q])
        angles = self._initial_angles(chains)
        return (jnp.asarray(q), jnp.asarray(lp), keys, angles,
                initialize_dual_averaging(angles)), seeds

    def _load_resume(self, path, chains):
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata"].item()))
            if meta.get("checkpoint_schema"
                        ) != 1 or not meta.get("reference_frozen"):
                raise ValueError(
                    "Only frozen schema-1 checkpoints can be resumed"
                )
            if meta["model_fingerprint"] != self.model.fingerprint:
                raise ValueError(
                    "Checkpoint model, data, priors, or basis does not match"
                )
            if meta["kernel_fingerprint"] != self.kernel_fingerprint:
                raise ValueError(
                    "LR-SOL settings differ from the frozen checkpoint"
                )
            q, lp = np.array(d["theta"]), np.array(d["logposterior"])
            keys, angles = np.array(d["keys"]), np.array(d["angles"])
            angle_shape = self._initial_angles(chains).shape
            if q.shape != (chains, self.model.dim) or keys.shape != (
                    chains, 2) or angles.shape != angle_shape:
                raise ValueError(
                    "Checkpoint chains or dimensions do not match"
                )
            if self.shared_angles:
                if not np.array_equal(
                        angles, np.broadcast_to(angles[0], angles.shape)):
                    raise ValueError(
                        "Checkpoint shared angles differ by chain")
            current = np.asarray([self.model.validate_theta(x) for x in q])
            if not np.allclose(current, lp, rtol=1e-10, atol=1e-8):
                raise ValueError(
                    "Recomputed exact log posterior does not match checkpoint")
        reference_path = Path(path).resolve().parent / "frozen_reference.npz"
        if not reference_path.exists():
            raise FileNotFoundError(
                "Keep frozen_reference.npz beside checkpoint.npz"
            )
        ref = self._load_reference(reference_path)
        if ref.digest != meta["frozen_reference_digest"]:
            raise ValueError("Frozen reference checksum mismatch")
        a = jnp.asarray(angles)
        return (jnp.asarray(q), jnp.asarray(current), jnp.asarray(keys), a,
                initialize_dual_averaging(a)), ref, meta

    def run(self, *, samples=20000, chains=5, seed=12345, output=None,
            chunk_size=250, initial_theta=None, initial_states=None,
            resume_from=None, progress=True):
        """Run discarded warmup and retain exact-target transitions.

        output enables .npy memory mapping and per-chunk atomic checkpoints.
        resume_from resumes ONLY frozen retained sampling, in a NEW output
        directory, without rerunning adaptation or reusing PRNG keys. It adds
        `samples` draws per chain, leaving the previous segment untouched.
        All requested draws are retained without thinning.
        """
        integer("samples", samples, 1)
        integer("chains", chains, 1)
        integer("chunk_size", chunk_size, 1)
        integer("seed", seed)
        started = time.perf_counter()
        compile_start = self._compile_s
        self.adaptation_history = []
        directory = Path(
            output).expanduser().resolve() if output is not None else None
        if directory is not None:
            if directory.exists() and any(directory.iterdir()):
                raise FileExistsError(
                    "Output directory is not empty; use a new directory"
                )
            directory.mkdir(parents=True, exist_ok=True)
        model, cfg = self.model, self.adaptation
        if resume_from is not None and (initial_theta is not None
                                        or initial_states is not None):
            raise ValueError( "Cannot supply initial states when resuming" )
        if resume_from is None:
            if self.reference is None:
                if progress:
                    print(f"Building {self.sampler_name} Laplace reference...",
                          flush=True)
                self.reference, self.initialization_report = (
                    self._build_reference(initial_theta))
            else:
                model.validate_theta(self.reference.center)
                self.initialization_report = {
                    "reference_type": "supplied", "elapsed_s": 0.0
                }
            state, seeds = self._initial_states(self.reference, chains, seed,
                                                initial_states)
            previous_draws = 0
        else:
            state, self.reference, previous = self._load_resume(
                resume_from, chains)
            seeds = previous["chain_seeds"]
            previous_draws = previous["total_retained_iterations"]
            self.initialization_report = {
                "reference_type": "resumed_frozen", "elapsed_s": 0.0
            }
        reference = self.reference
        setup_s = time.perf_counter() - started
        if directory is not None:
            model.mesh.save(directory / "mesh.npz")
            np.savez_compressed(
                directory / "data.npz", values=model.data.values,
                station_index=model.data.station_index,
                station_xy=model.data.station_xy, station_ids=np.asarray(
                    model.data.station_ids
                    or tuple(map(str, range(model.n_stations)))))
            np.savez_compressed(directory / "spde_basis.npz",
                                modes=model.spde.modes,
                                eigenvalues=model.spde.eigenvalues,
                                mass=model.spde.mass)
            _save_reference(directory / "initial_reference.npz", reference)
            _json_write(directory / "initialization_report.json",
                        self.initialization_report)
        warmup_started = time.perf_counter()
        phases = []
        iteration = 0
        warmup_accept = np.zeros(state[3].shape)
        warmup_invalid = np.zeros(state[3].shape)

        def phase(length, adapt, label, collect=False):
            nonlocal state, iteration
            t0 = time.perf_counter()
            history = []
            for first in range(0, length, chunk_size):
                size = min(chunk_size, length - first)
                state, out = self._execute(state, reference, size, adapt)
                if collect:
                    history.append(out[0])
                warmup_accept[:] += out[2].sum(axis=0)
                warmup_invalid[:] += out[5].sum(axis=0)
                iteration += size
                if progress:
                    acceptance = np.array2string(warmup_accept / iteration,
                                                 precision=4)
                    print(
                        f"{label}: {first+size}/{length}; "
                        f"cumulative acceptance={acceptance}", flush=True)
                    values = np.asarray(state[3])
                    if self.shared_angles:
                        values = values[0]
                    angles = np.array2string(np.rad2deg(values), precision=2)
                    print(f"  angles (degrees)={angles}", flush=True)
            phases.append({
                "phase": label, "iterations": length,
                "wall_s": time.perf_counter() - t0
            })
            return np.concatenate(history, axis=0) if history else None

        if resume_from is None:
            stabilization = getattr(cfg, "stabilize", 0)
            if stabilization:
                phase(stabilization, True, "initial stabilization")
            pooled_history = []
            for w in range(cfg.windows):
                state = self._reset_adaptation(state)
                history = phase(cfg.window_size, True,
                                f"reference window {w+1}/{cfg.windows}", True)
                # Use dual-averaged angle as the next window's starting value.
                angle = jnp.exp(state[4][..., 2])
                state = self._reset_adaptation((*state[:3], angle, state[4]))
                first = min(
                    len(history) - 1,
                    int(len(history) * (1 - cfg.pool_fraction)))
                pooled = history[first:]
                if getattr(cfg, "cumulative_pool", False):
                    pooled_history.append(pooled)
                    pooled = np.concatenate(pooled_history, axis=0)
                else:
                    pooled = pooled.reshape(-1, model.dim)
                before = np.asarray(state[0]).copy()
                reference, report = self._rebuild_reference(
                    pooled, reference, iteration)
                self.adaptation_history.append(report)
                if not np.array_equal(before, np.asarray(state[0])):
                    raise RuntimeError(
                        "A reference rebuild changed live chain states")
                if directory is not None:
                    folder = directory / "adaptation"
                    folder.mkdir(exist_ok=True)
                    _save_reference(folder / f"reference_{w+1:03d}.npz",
                                    reference)
                    _json_write(folder / f"report_{w+1:03d}.json", report)
            state = self._reset_adaptation(state)
            if cfg.tune:
                phase(cfg.tune, True, "final angle tuning")
                angle = jnp.exp(state[4][..., 2])
                state = self._reset_adaptation((*state[:3], angle, state[4]))
            freeze_iteration = iteration
            frozen_digest = reference.digest
            frozen_angles = np.asarray(state[3]).copy()
            if cfg.settle:
                phase(cfg.settle, False, "fixed settling")
        else:
            freeze_iteration = previous["freeze_iteration"]
            frozen_digest = reference.digest
            frozen_angles = np.asarray(state[3]).copy()
        warmup_s = time.perf_counter() - warmup_started
        if reference.digest != frozen_digest or not np.array_equal(
                frozen_angles, np.asarray(state[3])):
            raise RuntimeError("Reference or angle changed after freezing")
        self.reference = reference
        if progress:
            values = frozen_angles
            if self.shared_angles:
                values = values[0]
            angles = np.array2string(np.rad2deg(values), precision=2)
            print(f"Frozen total angles (degrees)={angles}", flush=True)
        metadata = {
            "checkpoint_schema": 1, "model_fingerprint": model.fingerprint,
            "model": model.configuration(),
            "sampler": self.sampler_name, "shared_angles": self.shared_angles,
            "acceptance_blocks": list(self.block_names),
            "kernel": self.kernel_configuration(),
            "kernel_fingerprint": self.kernel_fingerprint,
            "adaptation": self._adaptation_configuration(),
            "laplace": self.laplace.to_dict(), "chain_seeds": seeds,
            "reference_frozen": True, "frozen_reference_digest": frozen_digest,
            "reference_file": "frozen_reference.npz",
            "frozen_angles": frozen_angles.tolist(),
            "freeze_iteration": int(freeze_iteration),
            "production_start_iteration": cfg.warmup
            if resume_from is None else previous["production_start_iteration"],
            "warmup_iterations_this_segment": iteration,
            "resume_from": str(resume_from) if resume_from else None,
            "segment_saved_draws": 0,
            "total_retained_iterations": previous_draws,
            "requested_draws_this_segment": samples, "chains": chains,
            "initialization_report": self.initialization_report,
            "adaptation_history": self.adaptation_history, "environment": {
                "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "jax": jax.__version__,
                "jax_backend": jax.default_backend(),
                "x64": bool(jax.config.jax_enable_x64),
                "platform": platform.platform()
            },
            "timing_scope": "common batched wall time across all chains",
            "complete": False
        }
        metadata.update(self._reference_metadata(reference))
        if metadata["shared_angles"]:
            metadata["shared_total_angles"] = frozen_angles[0].tolist()
        dtypes = {"accepted": bool, "invalid_proposal": bool}
        shapes = {
            "theta": (chains, samples, model.dim),
            "hyper_samples": (chains, samples, 4)
        }
        extra_shapes = self._extra_array_shapes(chains, samples)
        shapes.update(extra_shapes)
        if extra_shapes:
            metadata["extra_array_names"] = list(extra_shapes)
        for name in ARRAY_NAMES[2:6]:
            shapes[name] = self._stat_shape(chains, samples)
        arrays = {}
        for name in (*ARRAY_NAMES, *extra_shapes):
            shape = shapes.get(name, (chains, samples))
            dtype = dtypes.get(name, np.float64)
            arrays[name] = (np.lib.format.open_memmap(
                directory / (name + ".npy"), mode="w+", dtype=dtype,
                shape=shape) if directory is not None else np.empty(
                    shape, dtype=dtype))
        if directory is not None:
            _save_reference(directory / "frozen_reference.npz", reference)
            _json_write(directory / "metadata.json", metadata)
            _checkpoint(directory / "checkpoint.npz", *state[:4], reference,
                        metadata)
        sampling_started = time.perf_counter()
        sample_compile_start = self._compile_s
        sample_accept = np.zeros(state[3].shape)
        for first in range(0, samples, chunk_size):
            size = min(chunk_size, samples - first)
            state, out = self._execute(state, reference, size, False)
            q, lp, accepted, alpha, ratio, invalid = (np.swapaxes(a, 0, 1)
                                                      for a in out[:6])
            sl = slice(first, first + size)
            for name, value in zip(ARRAY_NAMES[:6],
                                   (q, lp, accepted, alpha, ratio, invalid)):
                arrays[name][:, sl] = value
            for name, value in zip(extra_shapes, out[6:]):
                arrays[name][:, sl] = np.swapaxes(value, 0, 1)
            arrays["hyper_samples"][:, sl] = np.exp(q[..., model.hyper_slice])
            arrays["xi_samples"][:, sl] = (
                model.xi_config.fixed_xi if model.shape_position is None else
                model.xi_config.xi_max * np.tanh(q[..., model.shape_position]))
            metadata["segment_saved_draws"] = first + size
            metadata[
                "total_retained_iterations"] = previous_draws + first + size
            if reference.digest != frozen_digest or not np.array_equal(
                    frozen_angles, np.asarray(state[3])):
                raise RuntimeError("Production reference/angle was modified")
            if directory is not None:
                for a in arrays.values():
                    a.flush()
                _checkpoint(directory / "checkpoint.npz", *state[:4],
                            reference, metadata)
            if progress:
                sample_accept += accepted.sum(axis=1)
                acceptance = np.array2string(sample_accept / (first + size),
                                             precision=4)
                print(
                    f"retained sampling: {first+size}/{samples}; "
                    f"cumulative acceptance={acceptance}", flush=True)
        sampling_s = time.perf_counter() - sampling_started
        total_run_s = time.perf_counter() - started
        metadata["complete"] = True
        metadata["timing"] = {
            "model_setup_s": model.setup_s, "sampler_setup_s": setup_s,
            "warmup_wall_s": warmup_s, "warmup_phases": phases,
            "reference_adaptation_s": sum(r["elapsed_s"]
                                          for r in self.adaptation_history),
            "mcmc_compilation_s": self._compile_s - compile_start,
            "sampling_compilation_s": self._compile_s - sample_compile_start,
            "sampling_wall_s": sampling_s, "sampler_total_s": total_run_s,
            "model_and_sampler_total_s": model.setup_s + total_run_s,
            "file_io_included_in_sampling_wall": directory is not None,
            "laplace_jit_included_in_initialization": True
        }
        metadata["gradient_counts"] = self._gradient_counts(
            samples, chains, iteration)
        metadata["warmup_acceptance_by_chain"] = (
            warmup_accept / iteration).tolist() if iteration else None
        metadata["warmup_invalid_by_chain"] = (
            warmup_invalid / iteration).tolist() if iteration else None
        metadata["retained_acceptance_by_chain"] = arrays["accepted"].mean(
            axis=1).tolist()
        if directory is not None:
            _checkpoint(directory / "checkpoint.npz", *state[:4], reference,
                        metadata)
            _json_write(directory / "metadata.json", metadata)
        result = MCMCResult(arrays, metadata,
                            np.asarray(state[0]).copy(), directory)
        self.last_result = result
        self.final_keys = np.asarray(state[2]).copy()
        if directory is not None:
            (directory / "summary.txt").write_text(result.summary() + "\n")
        return result
