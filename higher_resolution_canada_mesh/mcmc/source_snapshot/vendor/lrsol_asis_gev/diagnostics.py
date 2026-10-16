"""Rank-normalized R-hat, bulk/tail ESS, MCSE and explicitly scoped screens."""
import json
from pathlib import Path
import warnings
import numpy as np
from .likelihood import return_level


class DiagnosticReport:

    def __init__(self, table, screen):
        self.table = table
        self.screen = screen

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(path / "diagnostics.csv", index=False)
        (path / "diagnostics.json").write_text(
            json.dumps(self.screen, indent=2, allow_nan=False))


def diagnostics(result, model=None, *, include_latent=True, probe_points=None,
                return_periods=(10, 20, 50, 100), parameter_chunk=64,
                point_chunk=16, rhat_limit=1.01, ess_min=400, save_to=None):
    """Default scope: ALL sampler coordinates, natural hyperparameters, xi, lp.

    Optional physical-field and return-level probes are explicitly identified
    in the report. No claim is made about unmonitored prediction locations.
    ESS/s uses pooled-chain ESS divided by COMMON batch wall time, not by a
    per-chain time allocation. Constant/stuck sampled coordinates fail.
    """
    try:
        import arviz as az
        import pandas as pd
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            "Install arviz, pandas, and xarray for diagnostics") from exc
    if result.chains < 2 or result.samples < 4:
        raise ValueError(
            "R-hat requires at least two chains and four retained draws")
    if (parameter_chunk < 1 or point_chunk < 1
            or ess_min <= 0 or rhat_limit <= 1):
        raise ValueError("Invalid diagnostic settings")
    if model is not None:
        result._check_model(model)
    rows = []
    seconds = result.metadata.get("timing", {}).get("sampling_wall_s", np.nan)

    def process(values, names):
        values = np.asarray(values)
        if values.ndim == 2:
            values = values[..., None]
        for first in range(0, values.shape[-1], parameter_chunk):
            a = values[..., first:first + parameter_chunk]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                data = xr.Dataset(
                    {"value": (("chain", "draw", "coordinate"), a)})
                rh = np.asarray(az.rhat(data, method="rank")["value"])
                bulk = np.asarray(az.ess(data, method="bulk")["value"])
                tail = np.asarray(az.ess(data, method="tail")["value"])
                mcse = np.asarray(az.mcse(data, method="mean")["value"])
            for k in range(a.shape[-1]):
                x = a[..., k]
                finite = np.isfinite(x).all()
                constant = bool(np.ptp(x) == 0)
                stuck = bool(np.any(np.ptp(x, axis=1) == 0))
                passed = bool(
                    finite and not stuck
                    and np.isfinite([rh[k], bulk[k], tail[k], mcse[k]]).all()
                    and rh[k] < rhat_limit and bulk[k] >= ess_min
                    and tail[k] >= ess_min)
                centered = x - x.mean(axis=1, keepdims=True)
                denominator = np.sum(centered * centered)
                lag_one = (np.sum(centered[:, :-1] * centered[:, 1:])
                           / denominator if denominator > 0 else np.nan)
                rows.append({
                    "parameter": names[first + k], "mean": float(np.mean(x)),
                    "sd": float(np.std(x, ddof=1)), "rhat": float(
                        rh[k]), "ess_bulk": float(bulk[k]), "ess_tail": float(
                            tail[k]), "mcse_mean": float(mcse[k]),
                    "constant": constant, "stuck_chain": stuck, "pass": passed,
                    "autocorrelation_lag1": float(lag_one),
                    "ess_bulk_per_second": float(bulk[k] / seconds),
                    "ess_tail_per_second": float(tail[k] / seconds)
                })

    d = result.theta.shape[-1]
    latent_dim = 2 * result.metadata["model"]["mesh_vertices"]
    start = 0 if include_latent else latent_dim
    names = result.metadata["model"]["parameter_names"]
    for first in range(start, d, parameter_chunk):
        stop = min(first + parameter_chunk, d)
        process(result.theta[..., first:stop], names[first:stop])
    process(result.hyper_samples,
            ["rho_mu", "tau_mu", "rho_logsigma", "tau_logsigma"])
    if result.metadata["model"]["xi"]["fixed_xi"] is None:
        process(result.xi_samples, ["xi"])
    process(result.log_posterior, ["logposterior"])
    points = None
    if probe_points is not None:
        if model is None:
            raise ValueError(
                "A matching model is required for physical-field diagnostics")
        points = np.asarray(probe_points, dtype=float)
        # Validate all probe locations once, even if the slice is empty.
        model.mesh.interpolation(points)
        for first in range(0, len(points), point_chunk):
            p = points[first:first + point_chunk]
            values = {"mu": [], "logsigma": [], "sigma": []}
            for T in return_periods:
                values[f"z{T:g}"] = []
            for _, _, mu, eta, xi in result.iter_predictors(model, p):
                values["mu"].append(mu)
                values["logsigma"].append(eta)
                values["sigma"].append(np.exp(eta))
                for T in return_periods:
                    values[f"z{T:g}"].append(
                        return_level(mu, eta, xi[:, None], T))
            for label, blocks in values.items():
                a = np.concatenate(blocks,
                                   axis=0).reshape(result.chains,
                                                   result.samples, len(p))
                process(a,
                        [f"{label}_probe[{first+i}]" for i in range(len(p))])
    table = pd.DataFrame(rows)

    def finite_extreme(column, operation):
        a = table[column].to_numpy()
        return float(operation(a)) if np.isfinite(a).all() else None

    screen = {
        "pass": bool(table["pass"].all()), "parameters_screened": len(table),
        "failed_parameters": int(
            (~table["pass"]).sum()), "rhat_threshold_strict": rhat_limit,
        "minimum_bulk_and_tail_ess": ess_min, "max_rhat": finite_extreme(
            "rhat", np.max), "min_bulk_ess": finite_extreme(
                "ess_bulk",
                np.min), "min_tail_ess": finite_extreme("ess_tail", np.min),
        "all_sampler_coordinates_included": bool(include_latent),
        "probe_points": points.tolist() if points is not None else [],
        "return_periods_at_probes": list(return_periods) if points is not None
        else [], "physical_fields_screened_everywhere": False,
        "interpretation": "Diagnostic screen; does not establish convergence",
        "timing_scope": "pooled-chain ESS / common batched sampling wall time"
    }
    report = DiagnosticReport(table, screen)
    if save_to is not None:
        report.save(save_to)
    return report
