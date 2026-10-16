"""Fit block maxima using median-reference blocked LR-SOL ASIS."""
import argparse
import json
from pathlib import Path

import numpy as np

from .config import NormalPrior, XiConfig
from .data import ObservationData
from .mesh import TriMesh
from .model import SpatialGEV
from .priors import PCPrior
from .sampling import sample


def _intercept(value):
    if isinstance(value, dict):
        return NormalPrior(**value)
    if (value is None or isinstance(value, bool) or not np.isscalar(value)
            or not np.isfinite(value)):
        raise ValueError("An intercept needs a fixed number or {mean, sd}")
    return float(value)


def model_from_config(path):
    path = Path(path).expanduser().resolve()
    cfg = json.loads(path.read_text())
    required = {
        "mesh", "data", "mu_prior", "logsigma_prior", "mu_intercept",
        "logsigma_intercept", "coordinate_units", "response_units"
    }
    allowed = required | {
        "xi", "lrsol", "centered", "adaptation", "laplace",
        "shared_angles", "run", "probe_station_indices"
    }
    if not isinstance(cfg, dict):
        raise ValueError("Fit configuration must be a JSON object")
    if required - cfg.keys():
        raise ValueError(
            f"Missing configuration keys: {sorted(required - cfg.keys())}")
    if cfg.keys() - allowed:
        raise ValueError(
            f"Unknown configuration keys: {sorted(cfg.keys() - allowed)}")
    mu_prior = PCPrior(**cfg["mu_prior"])
    logsigma_prior = PCPrior(**cfg["logsigma_prior"])
    mu_intercept = _intercept(cfg["mu_intercept"])
    logsigma_intercept = _intercept(cfg["logsigma_intercept"])
    for key in ("coordinate_units", "response_units"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"{key} must be a nonempty string")

    def resolve(filename):
        p = Path(filename).expanduser()
        return p if p.is_absolute() else path.parent / p

    data_path = resolve(cfg["data"])
    data = (ObservationData.from_csv(data_path) if data_path.suffix.lower()
            == ".csv" else ObservationData.load(data_path))
    model = SpatialGEV(data, mesh=TriMesh.load(resolve(
        cfg["mesh"])), mu_prior=mu_prior, logsigma_prior=logsigma_prior,
                       mu_intercept=mu_intercept,
                       logsigma_intercept=logsigma_intercept,
                       xi=XiConfig(**cfg.get("xi", {})),
                       coordinate_units=cfg["coordinate_units"],
                       response_units=cfg["response_units"])
    return model, cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON fit settings")
    parser.add_argument("--output", required=True, help="New/empty directory")
    parser.add_argument("--resume", help="Frozen checkpoint.npz to continue")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--field-summary", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        model, cfg = model_from_config(args.config)
        options = {
            name: cfg[name]
            for name in ("lrsol", "centered", "adaptation", "laplace",
                         "shared_angles") if name in cfg
        }
        run = cfg.get("run", {})
        if not isinstance(run, dict):
            raise ValueError("run settings must be a JSON object")
        unknown = run.keys() - {"samples", "chains", "seed", "chunk_size"}
        if unknown:
            raise ValueError(f"Unknown run options: {sorted(unknown)}")
        points = None
        if args.diagnostics and "probe_station_indices" in cfg:
            ids = np.asarray(cfg["probe_station_indices"])
            if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                    or np.any(ids < 0) or np.any(ids >= model.n_stations)):
                raise ValueError("probe_station_indices are out of bounds")
            points = model.data.station_xy[ids]
        if not args.quiet:
            print(
                f"Fixed mesh: {model.n_vertices} vertices; "
                f"{model.n_stations} stations", flush=True)
        result = sample(model, **options, **run, output=args.output,
                        resume_from=args.resume, progress=not args.quiet)
        print(result.summary(), flush=True)
        if args.diagnostics:
            report = result.diagnostics(model, probe_points=points,
                                        save_to=args.output)
            print(json.dumps(report.screen, indent=2), flush=True)
        if args.field_summary:
            summary = result.field_summary(model, on_mesh=True)
            np.savez_compressed(
                Path(args.output) / "mesh_posterior_summary.npz",
                vertices=model.mesh.vertices, triangles=model.mesh.triangles,
                **summary)
        return 0
    except (ValueError, TypeError, RuntimeError, FileNotFoundError,
            FileExistsError, ImportError) as error:
        parser.error(str(error))
