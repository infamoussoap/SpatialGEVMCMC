"""Assess completed area-weighted regional quantities without new fits.

Additional functional diagnostics never trigger sampling extensions.
Constant finite-pool exceedance columns retain undefined R-hat/ESS and
zero mean MCSE conditional on that pool; they are not passing screens.
"""
import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import warnings

from plot_results import (COUNTRIES, LABELS, METHODS, UNIT_NAMES,
                          available_country, file_hash, fraction_summary,
                          read_json)

import arviz as az
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
THRESHOLDS = dict(rhat_strictly_below=1.01, minimum_bulk_ess=400,
                  minimum_tail_ess=400)
SELECTED = dict(UK=100., France=40., Canada=100.)
NUMERICAL_CONSTANT_TOLERANCE = 1e-12
INTERVAL_ORDER_TOLERANCE = 1e-10


def load_country(country):
    ready, reason = available_country(country)
    if not ready:
        raise ValueError(country + ': ' + reason)
    folder = HERE / 'outputs' / country
    regions = read_json(folder / 'regions.json')
    thresholds = np.load(folder / 'thresholds.npy', allow_pickle=False)
    if thresholds.ndim != 1 or np.any(np.diff(thresholds) <= 0):
        raise ValueError('Thresholds must increase strictly')
    arrays = {}
    for method in METHODS:
        average = np.load(folder / method / 'area_average.npy', mmap_mode='r')
        fraction = np.load(folder / method / 'exceedance.npy', mmap_mode='r')
        if (average.ndim != 2 or average.shape[1] != len(regions)
                or fraction.shape != (len(average), len(regions),
                                       len(thresholds))):
            raise ValueError('Regional output shapes disagree: ' + method)
        arrays[method] = dict(average=average, fraction=fraction)
        bounds = [folder / method / ('exceedance_' + end + '.npy')
                  for end in ['lower', 'upper']]
        if any(path.exists() for path in bounds):
            if not all(path.exists() for path in bounds):
                raise ValueError('Incomplete exceedance bounds: ' + method)
            for name, path in zip(['fraction_lower', 'fraction_upper'],
                                   bounds):
                array = np.load(path, mmap_mode='r')
                if array.shape != fraction.shape:
                    raise ValueError('Exceedance bound shape: ' + method)
                arrays[method][name] = array
    summary_path = ROOT / 'results' / country / 'mcmc/summary.json'
    summary = read_json(summary_path)
    chains, retained = summary['chains'], summary['samples_per_chain']
    if chains != 5 or len(arrays['MCMC']['average']) != chains * retained:
        raise ValueError('MCMC regional rows do not match '
                         'full retained chains')
    original = summary.get('convergence', {}).get('thresholds', {})
    for key, expected in [('rhat_strictly_below', 1.01),
                           ('ess_bulk_min', 400), ('ess_tail_min', 400)]:
        if original and original[key] != expected:
            raise ValueError('Original diagnostic threshold changed: ' + key)
    return folder, regions, thresholds, arrays, chains, retained, summary_path


def diagnostic_rows(values, labels, chains, retained, chunk_size=16):
    """Compute rank diagnostics and mean MCSE in bounded coordinate blocks.

    Parameters
    ----------
    values : (chains * retained, coordinates) array-like
        Complete chain-major posterior functionals, with no thinning.
    labels : list of dict
        Metadata for each coordinate; copied into its diagnostic row.
    chains, retained : int
        Number of chains and saved draws per chain.
    chunk_size : int
        Maximum number of coordinates passed to ArviZ together.
    """
    if values.shape != (chains * retained, len(labels)):
        raise ValueError('Diagnostic coordinates and '
                         'chain dimensions disagree')
    bulk_min = THRESHOLDS['minimum_bulk_ess']
    tail_min = THRESHOLDS['minimum_tail_ess']
    rows = []
    for first in range(0, len(labels), chunk_size):
        stop = min(first + chunk_size, len(labels))
        flat = np.asarray(values[:, first:stop], dtype=float)
        array = flat.reshape(chains, retained, stop - first)
        finite = np.isfinite(array).all(axis=(0, 1))
        with np.errstate(invalid='ignore', over='ignore'):
            ranges = np.ptp(flat, axis=0)
            constant = finite & (ranges == 0)
            stuck = np.any(np.ptp(array, axis=1) == 0, axis=0)
            mean = flat.mean(axis=0)
            sd = flat.std(axis=0, ddof=1)
        mean[constant] = flat[0, constant]
        sd[constant] = 0.
        area_fraction = np.array([row.get('functional')
            == 'exceedance_fraction' for row in labels[first:stop]])
        numerical_constant = (finite & area_fraction & (ranges > 0)
            & (ranges <= NUMERICAL_CONSTANT_TOLERANCE))
        selected = np.flatnonzero(finite & ~constant & ~numerical_constant)
        estimable_length = chains >= 2 and retained >= 4
        names = ['rhat', 'ess_bulk', 'ess_tail', 'ess_mean', 'mcse_mean']
        diagnostics = {key: np.full(stop - first, np.nan) for key in names}
        diagnostics['mcse_mean'][constant] = 0.
        if len(selected) and estimable_length:
            data = xr.Dataset({'value': (('chain', 'draw', 'coordinate'),
                                         array[:, :, selected])})
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                results = dict(rhat=az.rhat(data, method='rank')['value'],
                    ess_bulk=az.ess(data, method='bulk')['value'],
                    ess_tail=az.ess(data, method='tail')['value'],
                    ess_mean=az.ess(data, method='mean')['value'],
                    mcse_mean=az.mcse(data, method='mean')['value'])
            for key, result in results.items():
                diagnostics[key][selected] = np.asarray(result)

        for j, label in enumerate(labels[first:stop]):
            estimated = bool(finite[j] and not constant[j]
                and not numerical_constant[j]
                and estimable_length and np.isfinite(sd[j]) and sd[j] > 0
                and all(np.isfinite(statistic[j]) for statistic in
                        diagnostics.values())
                and diagnostics['mcse_mean'][j] > 0)
            passed = bool(estimated and not stuck[j]
                and diagnostics['rhat'][j] < THRESHOLDS['rhat_strictly_below']
                and diagnostics['ess_bulk'][j] >= bulk_min
                and diagnostics['ess_tail'][j] >= tail_min)
            if not finite[j]:
                status = 'nonfinite_draws'
            elif constant[j]:
                status = 'constant_finite_pool_undefined_diagnostics'
            elif numerical_constant[j]:
                status = 'numerically_constant_area_fraction'
            elif not estimable_length:
                status = 'insufficient_retained_length'
            elif stuck[j]:
                status = 'stuck_chain'
            elif not estimated:
                status = 'undefined_diagnostics'
            else:
                status = 'pass' if passed else 'screen_failed'
            row = dict(label, chains=chains, retained_per_chain=retained,
                total_draws=chains * retained, finite_draws=bool(finite[j]),
                constant_finite_pool=bool(constant[j]),
                numerically_constant=bool(numerical_constant[j]),
                empirical_range=float(ranges[j]) if finite[j] else np.nan,
                numerical_constant_range_tolerance=(
                    NUMERICAL_CONSTANT_TOLERANCE if area_fraction[j] else 0.),
                stuck_chain=bool(stuck[j]),
                empirical_mean=float(mean[j]) if finite[j] else np.nan,
                empirical_sd=float(sd[j]) if finite[j] else np.nan,
                diagnostics_estimable=estimated, passed=passed, status=status,
                conditional_constant_pool_mcse=bool(constant[j]))
            row['moment_scope'] = ('Bounded area fraction' if label.get(
                'functional') == 'exceedance_fraction' else
                'Mean, SD and mean MCSE are empirical finite-run summaries; '
                'finite population moments are not assumed.')
            row.update({key: float(value[j])
                        for key, value in diagnostics.items()})
            rows.append(row)
    return rows


def accuracy_row(sample, reference):
    """Compare empirical scalar laws without resampling or Gaussian fits."""
    sample = np.asarray(sample, dtype=float)
    reference = np.asarray(reference, dtype=float)
    finite = bool(np.isfinite(sample).all() and np.isfinite(reference).all())
    names = ['approximate_empirical_mean', 'reference_empirical_mean',
             'approximate_empirical_sd', 'reference_empirical_sd',
             'empirical_mean_difference', 'empirical_D', 'empirical_S',
             'K', 'L', 'U',
             'interval_content', 'approximate_q025', 'approximate_q975',
             'reference_q025', 'reference_q975', 'approximate_median',
             'reference_median', 'reference_q25', 'reference_q75',
             'reference_IQR', 'median_difference',
             'IQR_normalized_median_error']
    result = dict.fromkeys(names, np.nan)
    result.update(approximation_draws=len(sample),
        reference_draws=len(reference),
        finite_draws=finite, standardized_empirical_errors_defined=False,
        IQR_normalized_median_error_defined=False,
        moment_scope='Means, SDs and D/S are empirical finite-run summaries; '
                     'finite posterior population moments are not assumed.',
        status='nonfinite_draws')
    if not finite:
        return result

    mean, ref_mean = sample.mean(), reference.mean()
    sd, ref_sd = sample.std(ddof=1), reference.std(ddof=1)
    if np.ptp(reference) == 0:
        ref_mean, ref_sd = reference[0], 0.
    if np.ptp(sample) == 0:
        mean, sd = sample[0], 0.
    lower, upper = np.quantile(sample, [.025, .975], method='inverted_cdf')
    rlower, rupper = np.quantile(reference, [.025, .975],
                                  method='inverted_cdf')
    median = np.quantile(sample, .5, method='inverted_cdf')
    q25, rmedian, q75 = np.quantile(reference, [.25, .5, .75],
                                     method='inverted_cdf')
    iqr = q75 - q25
    median_defined = bool(np.isfinite(iqr) and iqr > 0)
    defined = bool(np.isfinite(ref_sd) and ref_sd > 0)
    result.update(approximate_empirical_mean=float(mean),
        reference_empirical_mean=float(ref_mean),
        approximate_empirical_sd=float(sd),
        reference_empirical_sd=float(ref_sd),
        empirical_mean_difference=float(mean - ref_mean),
        empirical_D=float((mean - ref_mean) / ref_sd) if defined else np.nan,
        empirical_S=float(sd / ref_sd) if defined else np.nan,
        K=float(ks_2samp(sample, reference, method='asymp').statistic),
        L=float(np.mean(reference < lower)),
        U=float(np.mean(reference > upper)),
        interval_content=float(np.mean((reference >= lower)
                                       & (reference <= upper))),
        approximate_q025=float(lower), approximate_q975=float(upper),
        reference_q025=float(rlower), reference_q975=float(rupper),
        approximate_median=float(median), reference_median=float(rmedian),
        reference_q25=float(q25), reference_q75=float(q75),
        reference_IQR=float(iqr), median_difference=float(median - rmedian),
        IQR_normalized_median_error=float((median - rmedian) / iqr)
            if median_defined else np.nan,
        standardized_empirical_errors_defined=defined,
        IQR_normalized_median_error_defined=median_defined,
        status='defined' if defined else 'reference_sd_zero')
    return result


def interval_ks_bounds(reference_lower, reference_upper, sample_lower,
                       sample_upper):
    """Bound empirical KS over draw-wise numerical integration intervals.

    These bounds concern deterministic integral uncertainty for the saved
    finite pools. They are not Monte Carlo confidence bounds.
    """
    values = [np.asarray(array, dtype=float) for array in
              [reference_lower, reference_upper, sample_lower, sample_upper]]
    rlower, rupper, slower, supper = values
    if (any(array.ndim != 1 or not len(array) for array in values)
            or rlower.shape != rupper.shape or slower.shape != supper.shape
            or any(not np.isfinite(array).all() for array in values)):
        raise ValueError('Invalid draw-wise exceedance intervals')
    if (np.any(rlower - rupper > INTERVAL_ORDER_TOLERANCE)
            or np.any(slower - supper > INTERVAL_ORDER_TOLERANCE)):
        raise ValueError('Exceedance interval inversion exceeds tolerance')
    if np.any(rlower > rupper):
        rlower, rupper = np.minimum(rlower, rupper), np.maximum(rlower, rupper)
    if np.any(slower > supper):
        slower, supper = np.minimum(slower, supper), np.maximum(slower, supper)
    values = [rlower, rupper, slower, supper]

    grid = np.unique(np.concatenate(values))
    cdfs = [np.searchsorted(np.sort(array), grid, side='right') / len(array)
            for array in values]
    rmax, rmin, smax, smin = cdfs
    lower = max(0., np.max(smin - rmax), np.max(rmin - smax))
    upper = max(np.max(smax - rmin), np.max(rmax - smin))
    return float(lower), float(upper)


def diagnostic_summary(rows):
    frame = pd.DataFrame(rows)
    estimated = frame.diagnostics_estimable.to_numpy(dtype=bool)
    selected = frame.loc[estimated]
    nonconstant = frame.loc[~frame.constant_finite_pool
                            & ~frame.numerically_constant]
    extrema = {}
    for key, operation in [('rhat', 'max'), ('ess_bulk', 'min'),
                            ('ess_tail', 'min'), ('mcse_mean', 'max')]:
        extrema[key] = (None if selected.empty
                        else float(getattr(selected[key], operation)()))
    return dict(requested_coordinates=len(frame),
        estimable_coordinates=int(estimated.sum()),
        constant_finite_pool_coordinates=int(frame.constant_finite_pool.sum()),
        numerically_constant_coordinates=int(frame.numerically_constant.sum()),
        nonfinite_coordinates=int((~frame.finite_draws).sum()),
        stuck_chain_coordinates=int(frame.stuck_chain.sum()),
        passed_coordinates=int(frame.passed.sum()),
        failed_estimable_coordinates=int((~selected.passed).sum()),
        undefined_nonconstant_coordinates=int(
            (~nonconstant.diagnostics_estimable).sum()),
        failed_nonconstant_coordinates=int((~nonconstant.passed).sum()),
        all_coordinates_estimable_and_pass=bool(frame.passed.all()),
        all_nonconstant_screens_pass=(None if nonconstant.empty
                                     else bool(nonconstant.passed.all())),
        all_estimable_screens_pass=(None if selected.empty
                                    else bool(selected.passed.all())),
        extrema_over_estimable_coordinates=extrema)


def scalar_assessments(country, regions, arrays, chains, retained, chunk_size):
    reference = arrays['MCMC']['average']
    labels = [dict(country=country, functional='area_average',
        quantity_id='average:' + region['region_id'],
        region_id=region['region_id'], region=region['region'],
        unit=UNIT_NAMES[country]) for region in regions]
    diagnostics = diagnostic_rows(reference, labels, chains, retained,
                                   chunk_size=chunk_size)
    accuracy = []
    for j, label in enumerate(labels):
        for method in METHODS[1:]:
            accuracy.append(dict(label, method=method,
                method_label=LABELS[method], **accuracy_row(
                    arrays[method]['average'][:, j], reference[:, j])))

    for left, right in combinations(range(len(regions)), 2):
        label = dict(country=country, functional='contrast',
            quantity_id='contrast:' + regions[left]['region_id']
                        + ':' + regions[right]['region_id'],
            left_region_id=regions[left]['region_id'],
            left_region=regions[left]['region'],
            right_region_id=regions[right]['region_id'],
            right_region=regions[right]['region'], unit=UNIT_NAMES[country])
        contrast = reference[:, left] - reference[:, right]
        diagnostics += diagnostic_rows(contrast[:, None], [label], chains,
                                         retained, chunk_size=chunk_size)
        for method in METHODS[1:]:
            sample = arrays[method]['average'][:, left]
            sample = sample - arrays[method]['average'][:, right]
            accuracy.append(dict(label, method=method,
                method_label=LABELS[method], **accuracy_row(sample, contrast)))
    return diagnostics, accuracy


def integration_widths(data, region, points):
    result = np.full((2, points), np.nan)
    if 'fraction_lower' not in data:
        return result
    for first in range(0, points, 32):
        stop = min(first + 32, points)
        width = (data['fraction_upper'][:, region, first:stop]
                 - data['fraction_lower'][:, region, first:stop])
        result[0, first:stop] = width.max(axis=0)
        result[1, first:stop] = width.mean(axis=0)
    return result


def curve_assessments(country, regions, thresholds, arrays, chains, retained,
                      chunk_size):
    diagnostics, accuracy = [], []
    chosen = np.flatnonzero(np.isclose(thresholds, SELECTED[country],
                                       rtol=0, atol=1e-10))
    chosen = int(chosen[0]) if len(chosen) else None
    for j, region in enumerate(regions):
        labels = [dict(country=country, functional='exceedance_fraction',
            quantity_id='exceedance:' + region['region_id'] + ':' + str(k),
            region_id=region['region_id'], region=region['region'],
            threshold=float(value), threshold_index=k,
            threshold_unit=UNIT_NAMES[country], unit='area fraction')
            for k, value in enumerate(thresholds)]
        reference = arrays['MCMC']['fraction'][:, j, :]
        diagnostics += diagnostic_rows(reference, labels, chains, retained,
                                         chunk_size=chunk_size)
        ref_summary = fraction_summary(reference)
        ref_sd = np.std(reference, axis=0, ddof=1)
        ref_range = np.ptp(reference, axis=0)
        defined = ((ref_range > NUMERICAL_CONSTANT_TOLERANCE)
                   & np.isfinite(ref_sd) & (ref_sd > 0))
        ref_width = integration_widths(arrays['MCMC'], j, len(thresholds))
        for method in METHODS[1:]:
            values = arrays[method]['fraction'][:, j, :]
            summary = fraction_summary(values)
            sd = np.std(values, axis=0, ddof=1)
            width = integration_widths(arrays[method], j, len(thresholds))
            for k, label in enumerate(labels):
                row = dict(label, method=method, method_label=LABELS[method],
                    approximation_draws=len(values),
                    reference_draws=len(reference),
                    approximate_mean=float(summary[0, k]),
                    reference_mean=float(ref_summary[0, k]),
                    p=float(ref_summary[0, k]),
                    in_central_p_window=bool(.02 <= ref_summary[0, k] <= .98),
                    approximate_sd=float(sd[k]), reference_sd=float(ref_sd[k]),
                    reference_max_integration_width=float(ref_width[0, k]),
                    reference_mean_integration_width=float(ref_width[1, k]),
                    approximate_max_integration_width=float(width[0, k]),
                    approximate_mean_integration_width=float(width[1, k]),
                    reference_range=float(ref_range[k]),
                    DS_defined=bool(defined[k]),
                    reference_variation_status=('defined' if defined[k] else
                        'constant_finite_pool' if ref_range[k] == 0 else
                        'numerically_constant'),
                    D=float((summary[0, k] - ref_summary[0, k]) / ref_sd[k])
                        if defined[k] else np.nan,
                    S=float(sd[k] / ref_sd[k]) if defined[k] else np.nan,
                    L=float(np.mean(reference[:, k] < summary[1, k])),
                    U=float(np.mean(reference[:, k] > summary[3, k])),
                    mean_difference=float(summary[0, k] - ref_summary[0, k]),
                    q025_difference=float(summary[1, k] - ref_summary[1, k]),
                    median_difference=float(summary[2, k] - ref_summary[2, k]),
                    q975_difference=float(summary[3, k] - ref_summary[3, k]),
                    approximate_q025=float(summary[1, k]),
                    approximate_q975=float(summary[3, k]),
                    reference_q025=float(ref_summary[1, k]),
                    reference_q975=float(ref_summary[3, k]),
                    KS_selected_threshold=bool(k == chosen), K=np.nan,
                    K_numerical_lower=np.nan, K_numerical_upper=np.nan,
                    K_numerical_bounds_available=False,
                    K_reference_interval_inversions=0,
                    K_approximate_interval_inversions=0,
                    K_maximum_endpoint_adjustment=0.,
                    K_roundoff_envelopes_applied=False)
                if k == chosen:
                    row['K'] = float(ks_2samp(values[:, k], reference[:, k],
                                              method='asymp').statistic)
                    data = arrays[method]
                    ref_data = arrays['MCMC']
                    have_bounds = all('fraction_lower' in item
                                      for item in [data, ref_data])
                    if have_bounds:
                        rlo = ref_data['fraction_lower'][:, j, k]
                        rhi = ref_data['fraction_upper'][:, j, k]
                        slo = data['fraction_lower'][:, j, k]
                        shi = data['fraction_upper'][:, j, k]
                        low, high = interval_ks_bounds(rlo, rhi, slo, shi)
                        rinv = np.maximum(rlo - rhi, 0.)
                        sinv = np.maximum(slo - shi, 0.)
                        if (row['K'] < low - 1e-12
                                or row['K'] > high + 1e-12):
                            raise ValueError('Midpoint KS outside its bounds')
                        row.update(K_numerical_lower=low,
                            K_numerical_upper=high,
                            K_numerical_bounds_available=True,
                            K_reference_interval_inversions=int(
                                np.count_nonzero(rinv)),
                            K_approximate_interval_inversions=int(
                                np.count_nonzero(sinv)),
                            K_maximum_endpoint_adjustment=float(
                                max(rinv.max(), sinv.max())),
                            K_roundoff_envelopes_applied=bool(
                                np.any(rinv) or np.any(sinv)))
                accuracy.append(row)
        print(country, region['region'], 'functional assessment complete',
              flush=True)
    return diagnostics, accuracy, chosen


def assess_country(country, chunk_size=16):
    (source, regions, thresholds, arrays, chains, retained,
     summary_path) = load_country(country)
    folder = HERE / 'assessments' / country
    folder.mkdir(parents=True, exist_ok=True)
    scalar_diagnostics, scalar_accuracy = scalar_assessments(
        country, regions, arrays, chains, retained, chunk_size)
    curve_diagnostics, curve_accuracy, chosen = curve_assessments(
        country, regions, thresholds, arrays, chains, retained, chunk_size)
    frames = dict(functional_diagnostics=pd.DataFrame(
                      scalar_diagnostics + curve_diagnostics),
                  approximation_accuracy=pd.DataFrame(scalar_accuracy),
                  curve_accuracy=pd.DataFrame(curve_accuracy))
    outputs = []
    for name, frame in frames.items():
        path = folder / (name + '.csv')
        frame.to_csv(path, index=False)
        outputs.append(path)
    inputs = [source / name for name in ['regions.json', 'thresholds.npy',
                                         'complete.json']]
    if (source / 'configuration.json').exists():
        inputs += [source / 'configuration.json']
    inputs += [source / method / name for method in METHODS
               for name in ['area_average.npy', 'exceedance.npy']]
    inputs += [source / method / ('exceedance_' + end + '.npy')
               for method in METHODS for end in ['lower', 'upper']
               if 'fraction_lower' in arrays[method]]
    inputs += [summary_path]
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        country=country, chains=chains, retained_per_chain=retained,
        original_sampler_summary=read_json(summary_path),
        scalar_functional_screens=diagnostic_summary(scalar_diagnostics),
        exceedance_grid_screens=diagnostic_summary(curve_diagnostics),
        region_area_average_pass={row['region_id']: row['passed']
            for row in scalar_diagnostics
            if row['functional'] == 'area_average'},
        contrast_pass={row['quantity_id']: row['passed']
            for row in scalar_diagnostics if row['functional'] == 'contrast'},
        thresholds=THRESHOLDS, coordinate_chunk_size=chunk_size,
        selected_curve_KS_threshold=SELECTED[country],
        selected_curve_KS_grid_index=chosen,
        selected_curve_KS_available=chosen is not None,
        mcse='ArviZ mean MCSE using mean-specific effective sample size',
        unbounded_moment_scope='For area averages and contrasts, means, SDs, '
            'D/S and mean MCSE are empirical finite-run summaries only. '
            'They do not assume or certify finite population moments or a '
            'CLT. CDFs, medians, posterior quantiles, IQR-normalized median '
            'errors, KS statistics and sign probabilities are primary.',
        constant_pool_policy='R-hat and ESS remain undefined; mean MCSE is '
            'zero only conditional on the constant finite retained pool. '
            'Such columns never pass or establish posterior certainty.',
        numerical_constant_policy='For bounded area fractions only, a '
            'positive full retained range at most 1e-12 is flagged as '
            'numerically constant. Actual values, empirical range/SD and '
            'mean are retained; R-hat, ESS and mean MCSE remain undefined '
            'and the column does not pass. No output arrays are changed.',
        numerical_constant_range_tolerance=NUMERICAL_CONSTANT_TOLERANCE,
        stuck_coordinate_note='The stuck_chain flag means the reported '
            'functional is constant within at least one chain; it does not '
            'by itself mean that the full sampler state never moved.',
        interval_policy='Empirical inverted-CDF 2.5th/97.5th percentiles; '
            'pointwise posterior intervals, not MCSE or simultaneous bands.',
        KS_policy='Two-sample empirical maximum CDF discrepancy; only the '
            'statistic is reported, with no independence-based p-value. '
            'Selected-threshold midpoint KS is accompanied by deterministic '
            'lower/upper bounds from saved draw-wise integral intervals, '
            'when present. These are not Monte Carlo confidence bounds. '
            'An area-fraction integration error does not bound KS by the '
            'same number, especially near atoms.',
        curve_profile_policy='p is the MCMC posterior mean fraction at each '
            'original threshold. D is mean difference/reference SD, S is '
            'approximation SD/reference SD, L/U are strict reference masses '
            'below/above the approximate 2.5/97.5 percentiles. D/S remain '
            'undefined if the reference retained range is at most 1e-12. '
            'Actual empirical SDs and every threshold row are retained. '
            'Atoms can give tail masses below 0.025 without miscalibration. '
            'Profiles use saved integration midpoints. Absolute A bounds '
            'do not imply uniform D/S or tail-probability bounds, especially '
            'near p=0/1. Per-threshold maximum/mean integration widths are '
            'retained beside p and reference SD to identify such cases.',
        interpretation='Additional finite-run functional screens do not '
            'prove convergence or rule out common-chain bias. Constant '
            'extreme-threshold pools can be expected but remain undefined. '
            'No sampling extension or fit is triggered by this assessment.',
        samplers_advanced=False, fits_recomputed=False,
        software=dict(arviz=az.__version__, numpy=np.__version__),
        script_sha256=file_hash(Path(__file__)),
        inputs={str(path.relative_to(ROOT)): file_hash(path)
                for path in inputs},
        outputs={str(path.relative_to(HERE)): file_hash(path)
                 for path in outputs})
    path = folder / 'metrics_provenance.json'
    selected_intervals = [row for row in curve_accuracy
                          if row['K_numerical_bounds_available']]
    report['KS_roundoff_envelope_audit'] = dict(
        scope='Selected-threshold finite-pool KS bounds only',
        interval_order_tolerance=INTERVAL_ORDER_TOLERANCE,
        integration_tolerance_changed=False, saved_arrays_modified=False,
        policy='Reject interval inversion above 1e-10; replace smaller '
            'round-off inversions by outward min/max endpoints for the KS '
            'calculation only. Already ordered inputs are unchanged.',
        reference_count_across_comparisons=sum(row[
            'K_reference_interval_inversions'] for row in selected_intervals),
        approximate_count_across_comparisons=sum(
            row['K_approximate_interval_inversions']
            for row in selected_intervals),
        maximum_endpoint_adjustment=max((row['K_maximum_endpoint_adjustment']
            for row in selected_intervals), default=0.),
        comparisons=[{name: row[name] for name in ['region_id', 'method',
            'K_reference_interval_inversions',
            'K_approximate_interval_inversions',
            'K_maximum_endpoint_adjustment', 'K_roundoff_envelopes_applied']}
            for row in selected_intervals])
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('countries', nargs='*', choices=COUNTRIES,
                        default=COUNTRIES)
    parser.add_argument('--chunk-size', type=int, default=16)
    args = parser.parse_args()
    if args.chunk_size < 1:
        raise ValueError('Chunk size must be positive')
    path = HERE / 'assessment_manifest.json'
    manifest = read_json(path) if path.exists() else dict(countries={})
    processed, skipped = [], {}
    for country in args.countries:
        ready, reason = available_country(country)
        if not ready:
            skipped[country] = reason
            print('Skipping', country + ':', reason, flush=True)
            continue
        print('Assessing', country, flush=True)
        report = assess_country(country, args.chunk_size)
        manifest['countries'][country] = report
        processed.append(country)
    if not processed:
        print('No completed requested country outputs are available.')
        return
    manifest.update(updated_utc=datetime.now(timezone.utc).isoformat(),
        requested_countries=args.countries, processed_countries=processed,
        skipped_countries=skipped)
    text = json.dumps(manifest, indent=2, allow_nan=False) + '\n'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(text)
    temporary.replace(path)
    print('Saved', path, flush=True)


if __name__ == '__main__':
    main()
