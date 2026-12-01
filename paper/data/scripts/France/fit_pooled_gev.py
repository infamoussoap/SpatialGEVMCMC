"""Fit a constant GEV to pooled Météo-France station-year TX maxima.

The likelihood weights each retained station-year equally. The pooled fit
describes this archive's mixture of sites and years; it is not a spatial
model or a distribution for the annual maximum anywhere in France.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['text.usetex'] = True
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import genextreme
import scipy


ROOT = Path(__file__).resolve().parents[3]
RULES = json.loads((ROOT / 'data/preprocessing.json').read_text())
MINIMUM_COVERAGE = RULES['minimum_valid_day_fraction']
YEARS = np.arange(1996, 2026)
VALUE = 'annual_max_temperature_c'
PERIODS = np.array([2, 5, 10, 20, 50, 100])
sys.path.insert(0, str(ROOT))

from package._shared.preprocessing import select_annual


def write_json(path, record):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)

    path.write_text(json.dumps(record, indent=2, default=convert,
                               allow_nan=False) + '\n')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()


def as_boolean(values):
    parsed = values.astype(str).str.lower().map(
        {'true': True, 'false': False, '1': True, '0': False})
    if parsed.isna().any():
        raise ValueError('Unrecognized Boolean values in annual audit')
    return parsed.to_numpy(dtype=bool)


def read_annual(path):
    frame = pd.read_csv(path, dtype={'station_id': str})
    required = {'station_id', 'year', VALUE, 'n_valid_daily', 'completeness'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing required columns in {path}')
    if frame.duplicated(['station_id', 'year']).any():
        raise ValueError(f'Duplicate station-year keys in {path}')
    if not frame.year.isin(YEARS).all():
        raise ValueError(f'Unexpected years in {path}')

    return frame.sort_values(['station_id', 'year']).reset_index(drop=True)


def log_support_ratio(x):
    """Return log(1+x)/x and its derivative, including the x=0 limit."""
    ratio, derivative = np.empty_like(x), np.empty_like(x)
    small = np.abs(x) < 1e-4
    u = x[small]
    ratio[small] = 1 - u / 2 + u**2 / 3 - u**3 / 4 + u**4 / 5
    derivative[small] = -.5 + 2 * u / 3 - 3 * u**2 / 4 + 4 * u**3 / 5

    u = x[~small]
    ratio[~small] = np.log1p(u) / u
    derivative[~small] = (u / (1 + u) - np.log1p(u)) / u**2
    return ratio, derivative


def gev_objective(theta, values, weights):
    mu, log_sigma, xi = theta
    sigma = np.exp(log_sigma)
    z = (values - mu) / sigma
    u = xi * z
    if np.any(u <= -1):
        return 1e20, np.zeros(3)

    ratio, derivative = log_support_ratio(u)
    a = z * ratio
    if np.any(-a > 700):
        return 1e20, np.zeros(3)

    tail = np.exp(-a)
    b = 1 + xi - tail
    scaled = b / (1 + u)
    terms = log_sigma + (1 + xi) * a + tail
    score = np.array([-np.dot(weights, scaled) / sigma,
        weights.sum() - np.dot(weights, scaled * z),
        np.dot(weights, a + b * z**2 * derivative)])

    return np.dot(weights, terms) / weights.sum(), score / weights.sum()


def support_constraint(theta, extremes):
    mu, log_sigma, xi = theta
    inverse_sigma = np.exp(-log_sigma)
    z = (extremes - mu) * inverse_sigma
    values = 1 + xi * z - 1e-10
    jacobian = np.column_stack((np.full(2, -xi * inverse_sigma),
                                -xi * z, z))
    return values, jacobian


def make_starts(values, initial):
    starts = [] if initial is None else [np.asarray(initial, dtype=float)]
    quartiles = np.quantile(values, [.25, .5, .75])
    for xi in (-.3, 0, .2):
        theoretical = genextreme.ppf([.25, .5, .75], -xi)
        sigma = max((quartiles[2] - quartiles[0])
                    / (theoretical[2] - theoretical[0]), .1)
        mu = quartiles[1] - sigma * theoretical[1]

        for _ in range(20):
            if np.min(1 + xi * (values - mu) / sigma) > .05:
                break
            sigma *= 1.3
        starts.append(np.array([mu, np.log(sigma), xi]))

    return starts


def fit_gev(values, weights=None, initial=None, multiple=True):
    """Fit the usual mu/sigma/xi GEV by constrained maximum likelihood.

    Parameters
    ----------
    values : (N,) np.ndarray
        Annual block maxima in degrees Celsius.
    weights : (N,) np.ndarray or None
        Nonnegative likelihood multiplicities, used for year bootstraps.
    initial : (3,) np.ndarray or None
        Optional starting mu, sigma, xi in original units.
    multiple : bool
        Whether to optimize from several initial shape parameters.

    Returns
    -------
    fit : dict
        Estimates, optimizer checks, support diagnostics, and likelihood.
    """
    values = np.asarray(values, dtype=float)
    weights = np.ones(len(values)) if weights is None else np.asarray(weights)
    keep = weights > 0
    values, weights = values[keep], weights[keep]
    if len(values) < 4 or not np.isfinite(values).all():
        raise ValueError('At least four finite maxima are needed')

    center, spread = float(np.mean(values)), float(np.std(values))
    if spread <= 0:
        raise ValueError('Cannot fit a GEV to constant data')
    scaled = (values - center) / spread
    extremes = np.array([scaled.min(), scaled.max()])
    standardized = None
    if initial is not None:
        standardized = [(initial[0] - center) / spread,
                        np.log(initial[1] / spread), initial[2]]

    starts = make_starts(scaled, standardized)
    if not multiple and initial is not None:
        starts = starts[:1]

    # Temperatures are rounded to 0.1 C; aggregate equal values exactly.
    values, inverse = np.unique(values, return_inverse=True)
    weights = np.bincount(inverse, weights=weights)
    scaled = (values - center) / spread

    constraints = dict(type='ineq',
        fun=lambda theta: support_constraint(theta, extremes)[0],
        jac=lambda theta: support_constraint(theta, extremes)[1])
    candidates = []
    for start in starts:
        result = minimize(gev_objective, start, args=(scaled, weights),
            method='SLSQP', jac=True, constraints=constraints,
            bounds=[(-30, 30), (-8, 6), (-.95, 2)],
            options=dict(maxiter=800, ftol=1e-12))
        objective, gradient = gev_objective(result.x, scaled, weights)
        support = support_constraint(result.x, extremes)[0].min() + 1e-10
        gradient_norm = float(np.max(np.abs(gradient)))
        interior = -.9499 < result.x[2] < 1.9999
        valid = (result.success and np.isfinite(objective)
                 and objective < 1e19 and support > 0 and interior
                 and gradient_norm < 1e-5)
        candidates.append(dict(result=result, objective=objective,
            gradient_norm=gradient_norm, support=support, valid=bool(valid)))

    accepted = [candidate for candidate in candidates if candidate['valid']]
    if not accepted:
        if not multiple:
            return fit_gev(values, weights, initial, multiple=True)
        messages = [str(c['result'].message) for c in candidates]
        raise RuntimeError(f'No converged interior GEV solution: {messages}')

    best = min(accepted, key=lambda candidate: candidate['objective'])
    estimate = best['result'].x
    mu = center + spread * estimate[0]
    sigma, xi = spread * np.exp(estimate[1]), estimate[2]
    logpdf = genextreme.logpdf(values, -xi, loc=mu, scale=sigma)
    if not np.isfinite(logpdf).all():
        raise RuntimeError('Fitted density is not finite for every maximum')

    return dict(mu_c=float(mu), sigma_c=float(sigma), xi=float(xi),
        scipy_shape_c=float(-xi), log_likelihood=float(weights @ logpdf),
        n_observations=int(weights.sum()), optimizer_success=True,
        gradient_max_abs_mean_nll=best['gradient_norm'],
        minimum_support=float(best['support']),
        n_starts=len(starts), n_valid_starts=len(accepted),
        optimizer_iterations=int(best['result'].nit),
        upper_endpoint_c=None if xi >= 0 else float(mu - sigma / xi),
        lower_endpoint_c=None if xi <= 0 else float(mu - sigma / xi))


def quantiles(fit):
    return genextreme.ppf(1 - 1 / PERIODS, -fit['xi'],
                         loc=fit['mu_c'], scale=fit['sigma_c'])


def bootstrap_years(frame, fit, repetitions, seed):
    rng = np.random.default_rng(seed)
    years = np.sort(frame.year.unique())
    year_index = np.searchsorted(years, frame.year)
    values = frame[VALUE].to_numpy()
    initial = np.array([fit['mu_c'], fit['sigma_c'], fit['xi']])
    rows, failures = [], []

    for replicate in range(repetitions):
        drawn = rng.integers(0, len(years), size=len(years))
        weights = np.bincount(drawn, minlength=len(years))[year_index]
        try:
            estimate = fit_gev(values, weights, initial, multiple=False)
            row = dict(replicate=replicate, **estimate)
            row.update({f'quantile_{period}_c': value for period, value
                        in zip(PERIODS, quantiles(estimate))})
            rows.append(row)
        except (ValueError, RuntimeError) as error:
            failures.append(dict(replicate=replicate, error=str(error)))

        if (replicate + 1) % 25 == 0:
            print(f'Year bootstrap: {replicate + 1}/{repetitions}', flush=True)

    return pd.DataFrame(rows), failures


def yearly_summary(frame):
    grouped = frame.groupby('year')[VALUE]
    result = grouped.agg(n_stations='size', mean_c='mean', median_c='median',
                         minimum_c='min', maximum_c='max')
    for level in (.05, .25, .75, .95):
        result[f'q{int(level * 100):02d}_c'] = grouped.quantile(level)
    return result.reset_index()


def plot_diagnostics(frame, fit, yearly, output_dir):
    values = np.sort(frame[VALUE].to_numpy())
    probabilities = (np.arange(len(values)) + .5) / len(values)
    theoretical = genextreme.ppf(probabilities, -fit['xi'],
                                 loc=fit['mu_c'], scale=fit['sigma_c'])
    grid = np.linspace(values.min() - 1, values.max() + 1, 600)
    label = (f"GEV: mu={fit['mu_c']:.2f}, sigma={fit['sigma_c']:.2f}, "
             f"xi={fit['xi']:.3f}")
    blue, orange = '#205b86', '#d06a2b'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 150})
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 8.8),
                                layout='constrained')

    ax = axes[0, 0]
    ax.hist(values, bins=55, density=True, color=blue, alpha=.65,
            label='Pooled station-year maxima')
    ax.plot(grid, genextreme.pdf(grid, -fit['xi'], loc=fit['mu_c'],
                                 scale=fit['sigma_c']), color=orange, lw=2,
            label='Constant GEV density')
    ax.set(xlabel='Annual maximum daily TX (°C)', ylabel='Density',
           title='Pooled distribution')
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    ax.plot(values, probabilities, color=blue, label='Empirical CDF', lw=1.7)
    ax.plot(grid, genextreme.cdf(grid, -fit['xi'], loc=fit['mu_c'],
                                 scale=fit['sigma_c']), color=orange, lw=2,
            label='Constant GEV CDF')
    ax.set(xlabel='Annual maximum daily TX (°C)', ylabel='CDF',
           title='Distribution fit')
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    select = np.unique(np.linspace(0, len(values) - 1, 1500).astype(int))
    ax.scatter(theoretical[select], values[select], s=6, color=blue, alpha=.6)
    limits = [min(theoretical[0], values[0]), max(theoretical[-1], values[-1])]
    ax.plot(limits, limits, color=orange, lw=1.4)
    ax.set(xlabel='Fitted GEV quantile (°C)',
           ylabel='Observed annual maximum (°C)', title='Q-Q diagnostic')

    ax = axes[1, 1]
    ax.fill_between(yearly.year, yearly.q25_c, yearly.q75_c,
                    color=blue, alpha=.15, label='Station interquartile range')
    ax.plot(yearly.year, yearly.mean_c, color=blue, marker='o', ms=3,
            label='Mean across retained station-years')
    ax.set(xlabel='Year', ylabel='Annual maximum daily TX (°C)',
           title='Yearly pooled means; station composition varies')
    ax.legend(frameon=False, fontsize=8)

    figure.suptitle('Météo-France annual TX maxima, 1996–2025',
                    fontsize=14, y=.995)
    figure.text(.5, .95, label, ha='center', fontsize=12)
    figure.get_layout_engine().set(rect=(0, .035, 1, .88))
    figure.text(.5, .012,
        f'QTX 0/1; coverage ≥{100 * MINIMUM_COVERAGE:g}%. Equal year weights. '
        'Descriptive pooled fit; spatial dependence and heterogeneity remain.',
        ha='center', fontsize=8)
    for extension in ('png', 'pdf'):
        figure.savefig(output_dir / f'pooled_gev_diagnostics.{extension}',
                       dpi=200)
    plt.close(figure)


def load_sensitivities(input_dir):
    primary_path = input_dir / 'annual_maxima.csv'
    primary = read_annual(primary_path)
    if not np.isfinite(primary[VALUE]).all():
        raise ValueError('Primary annual maxima must be finite')
    if not (primary.completeness >= MINIMUM_COVERAGE - 1e-10).all():
        raise ValueError('Primary data violate the configured coverage')

    selections = {'primary_current_q01': primary}
    paths = [primary_path]
    audit_path = (ROOT / 'data/provenance/preprocessing_sources/France'
                  / 'annual_maxima_audit.csv')
    if audit_path.exists():
        audit = read_annual(audit_path)
        _, selected = select_annual(audit, 'station_id', VALUE, RULES)
        selected = selected.sort_values(['station_id', 'year'])
        keys = ['station_id', 'year']
        if not primary[keys].equals(selected.reset_index(drop=True)[keys]):
            raise ValueError('Primary data differ from current audit keys')
        np.testing.assert_array_equal(primary[VALUE], selected[VALUE])

        for threshold in (95, 98, 100):
            rules = dict(RULES, minimum_valid_day_fraction=threshold / 100)
            _, variant = select_annual(audit, 'station_id', VALUE, rules)
            selections[f'annual{threshold}_q01'] = variant
        summer = as_boolean(audit.passes_summer_95)
        annual90 = as_boolean(audit.passes_annual_90)
        selections['annual90_summer95_q01'] = audit.loc[annual90 & summer]
        paths.append(audit_path)

    counts = primary.groupby('station_id').size()
    selections['primary_stations_minimum_years_q01'] = primary[
        primary.station_id.isin(counts[counts.ge(
            RULES['minimum_accepted_years'])].index)].copy()
    selections['primary_stations_30years_q01'] = primary[
        primary.station_id.isin(counts[counts == len(YEARS)].index)].copy()
    alternate = audit_path.parent / 'annual_maxima_quality_019.csv'
    if alternate.exists():
        _, variant = select_annual(read_annual(alternate), 'station_id',
                                   VALUE, RULES)
        selections['current_q019'] = variant
        paths.append(alternate)

    return selections, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path,
                         default=ROOT / 'data/clean_data/France')
    parser.add_argument('--output-dir', type=Path,
                         default=ROOT / 'results/statistics/France/pooled_gev')
    parser.add_argument('--figure-dir', type=Path,
                         default=ROOT / 'results/plots/France')
    parser.add_argument('--bootstrap', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    start_time = time.monotonic()
    for path in (args.output_dir, args.figure_dir):
        path.mkdir(parents=True, exist_ok=True)

    selections, paths = load_sensitivities(args.input_dir)
    fits, parameters, return_levels = {}, [], []
    for label, frame in selections.items():
        fit = fit_gev(frame[VALUE].to_numpy())
        fit.update(n_stations=int(frame.station_id.nunique()),
                   n_years=int(frame.year.nunique()))
        fits[label] = fit
        parameters.append(dict(analysis=label, **fit))
        for period, value in zip(PERIODS, quantiles(fit)):
            return_levels.append(dict(analysis=label,
                reciprocal_exceedance_probability=int(period),
                nonexceedance_probability=float(1 - 1 / period),
                pooled_station_year_quantile_c=float(value)))
        print(f"{label}: n={len(frame)}, mu={fit['mu_c']:.4f}, "
              f"sigma={fit['sigma_c']:.4f}, xi={fit['xi']:.5f}", flush=True)

    primary = selections['primary_current_q01']
    primary_fit = fits['primary_current_q01']
    yearly = yearly_summary(primary)
    yearly.to_csv(args.output_dir / 'pooled_yearly_means.csv', index=False)
    pd.DataFrame(parameters).to_csv(args.output_dir / 'gev_parameters.csv',
                                     index=False)
    levels = pd.DataFrame(return_levels)
    plot_diagnostics(primary, primary_fit, yearly, args.figure_dir)

    bootstrap_info = dict(requested=args.bootstrap, available=False)
    if args.bootstrap > 0:
        draws, failures = bootstrap_years(primary, primary_fit, args.bootstrap,
                                           args.seed)
        draws.to_csv(args.output_dir / 'gev_year_bootstrap.csv', index=False)
        usable = len(draws) >= max(100, .95 * args.bootstrap)
        bootstrap_info.update(successful=len(draws), failed=len(failures),
            available=bool(usable), failures=failures,
            method='Percentile intervals from jointly resampled year blocks',
            seed=args.seed, n_year_blocks=int(primary.year.nunique()),
            limitations=('Preserves within-year spatial dependence and '
                'conditions on the observed station network. Assumes '
                'exchangeable years; serial dependence, trends, changing '
                'coverage, and site heterogeneity are not resolved. Only '
                '30 year blocks are available. Intervals are descriptive.'))

        if usable:
            intervals = {}
            for name in ('mu_c', 'sigma_c', 'xi'):
                intervals[name] = np.quantile(draws[name], [.025, .975])
            bootstrap_info['nominal_95_percentile_intervals'] = intervals
            selected = levels.analysis.eq('primary_current_q01')
            for period in PERIODS:
                match = selected & levels.reciprocal_exceedance_probability.eq(
                    period)
                lower, upper = np.quantile(draws[f'quantile_{period}_c'],
                                            [.025, .975])
                levels.loc[match, 'year_bootstrap_lower_95_c'] = lower
                levels.loc[match, 'year_bootstrap_upper_95_c'] = upper

    levels.to_csv(args.output_dir / 'gev_pooled_quantiles.csv', index=False)
    summary = dict(model='Constant-parameter GEV for pooled station-year TX',
        parameterization='F(x)=exp(-(1+xi*(x-mu)/sigma)^(-1/xi)); c=-xi',
        weighting='Equal weight per retained station-year; no station screen',
        primary_rule='Finite TX with QTX 0/1 and configured calendar coverage',
        support='1+xi*(x-mu)/sigma > 0; sigma > 0',
        optimizer=('SLSQP; analytic gradient; standardized data; '
                   'multiple starts'),
        numerical_search_shape_bounds=[-.95, 2],
        fits=fits, year_block_bootstrap=bootstrap_info,
        interpretation=('Quantiles describe a randomly selected retained '
            'station-year from the pooled archive. Reciprocal exceedance '
            'probabilities are not France-wide event return periods. The '
            'constant model ignores climate trends, site differences, '
            'elevation, spatial dependence, and unequal record lengths. '
            'Density/CDF/QQ diagnostics are descriptive; no IID goodness-of-'
            'fit p-value or IID standard error is reported.'),
        inputs={str(path): file_hash(path) for path in paths},
        software=dict(python=platform.python_version(), numpy=np.__version__,
                      pandas=pd.__version__, scipy=scipy.__version__),
        elapsed_seconds=time.monotonic() - start_time)
    write_json(args.output_dir / 'gev_summary.json', summary)


if __name__ == '__main__':
    main()
