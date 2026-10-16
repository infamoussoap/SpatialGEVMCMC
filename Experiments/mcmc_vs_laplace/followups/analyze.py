"""Follow-up diagnostics from saved LR-SOL ASIS and Laplace draws."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

from paths import laplace_case, mcmc_case

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree, distance
from scipy.stats import beta, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, average_precision_score,
                             precision_recall_curve)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import field_diagnostics, write_json
from lrsol_asis_gev import TriMesh
from lrsol_asis_gev.likelihood import return_level

BASE = Path(__file__).resolve().parent
OLD = BASE.parent
MCMC = mcmc_case
LAPLACE = laplace_case
DATASETS = ('UK', 'Canada')
SEED = 4317
REGIONS = ('South', 'Central', 'North', 'North10')


def stations_for(dataset):
    return pd.read_csv(ROOT / 'finalized_meshes' / dataset / 'stations.csv')


def spatial_groups(xy, offset=0, side=600):
    tiles = np.floor((xy - xy.min(axis=0) + offset) / side).astype(int)
    return np.unique(tiles, axis=0, return_inverse=True)[1]


def mean_mcse(values):
    """Conservative five-chain and nonoverlapping batch-mean mean MCSE."""
    chain_means = values.mean(axis=1)
    between = chain_means.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
    estimates = []
    for length in (100, 250, 500):
        batches = values.reshape(5, 5000 // length, length, -1).mean(2)
        variance = batches.var(axis=1, ddof=1).sum(axis=0)
        estimates.append(np.sqrt(variance / (25 * batches.shape[1])))
    return dict(mcse=np.maximum(between, estimates[1]),
                chain_mcse=between, batch100_mcse=estimates[0],
                batch250_mcse=estimates[1], batch500_mcse=estimates[2],
                chain_means=chain_means)


def bin_spread(mu, eta, cuts):
    count, spread = [], []
    index = (eta[..., None] > cuts[None, ...]).sum(axis=-1)
    for group in range(4):
        mask = index == group
        n = mask.sum(axis=0)
        total = np.where(mask, mu, 0).sum(axis=0)
        square = np.where(mask, mu * mu, 0).sum(axis=0)
        variance = (square - total * total / n) / (n - 1)
        count.append(n)
        spread.append(np.sqrt(np.maximum(variance, 0)))
    return np.asarray(count), np.asarray(spread)


def interval_metrics(m, lap):
    """Empirical Laplace endpoints; MCSE conditions on those endpoints."""
    flat = m.reshape(-1, m.shape[-1])
    q_m = np.quantile(flat, [.025, .975], axis=0)
    q_l = np.quantile(lap, [.025, .975], axis=0)
    content = (m >= q_l[0]) & (m <= q_l[1])
    upper = m > q_l[1]
    c_stats, u_stats = mean_mcse(content), mean_mcse(upper)
    # Order-statistic uncertainty of independent Gaussian-draw endpoints.
    size = len(lap)
    probabilities = []
    for p in (.025, .975):
        k = round(p * (size - 1)) + 1
        probabilities.extend(beta.ppf([.025, .975], k, size + 1 - k))
    limits = np.quantile(lap, probabilities, axis=0)
    c_endpoint_low = ((flat >= limits[1]) & (flat <= limits[2])).mean(0)
    c_endpoint_high = ((flat >= limits[0]) & (flat <= limits[3])).mean(0)
    u_endpoint_low = (flat > limits[3]).mean(0)
    u_endpoint_high = (flat > limits[2]).mean(0)
    result = dict(
        mcmc_mean=flat.mean(0), mcmc_sd=flat.std(0, ddof=1),
        laplace_draw_mean=lap.mean(0), laplace_draw_sd=lap.std(0, ddof=1),
        mcmc_q025=q_m[0], mcmc_q975=q_m[1], laplace_q025=q_l[0],
        laplace_q975=q_l[1], content=content.mean((0, 1)),
        upper_probability=upper.mean((0, 1)),
        endpoint_relative_error=q_l[1] / q_m[1] - 1,
        content_endpoint_low=c_endpoint_low,
        content_endpoint_high=c_endpoint_high,
        upper_endpoint_low=u_endpoint_low,
        upper_endpoint_high=u_endpoint_high)
    for prefix, stats in (('content', c_stats), ('upper', u_stats)):
        for name, value in stats.items():
            if name == 'chain_means':
                for chain in range(5):
                    result[f'{prefix}_chain{chain + 1}'] = value[chain]
            else:
                result[f'{prefix}_{name}'] = value
    return result


def membership(stations):
    order = np.argsort(stations.latitude.to_numpy(), kind='stable')
    regions = dict(zip(REGIONS[:3], np.array_split(order, 3)))
    regions['North10'] = order[-int(np.ceil(.1 * len(order))):]
    return regions


def process_draws(dataset, chunk=24):
    started = time.perf_counter()
    folder = BASE / dataset
    folder.mkdir(exist_ok=True)
    info = stations_for(dataset)
    size = len(info)
    mesh = TriMesh.load(ROOT / 'finalized_meshes' / dataset / 'mesh.npz')
    xy = info[['easting_km', 'northing_km']].to_numpy()
    interpolation = mesh.interpolation(xy)
    regions = membership(info)
    member_rows = [dict(region=name, station=int(s))
                   for name, ids in regions.items() for s in ids]
    pd.DataFrame(member_rows).to_csv(folder / 'region_members.csv',
                                      index=False)
    arrays, xi, cache = {}, {}, {}
    regional = {}
    for method, root in (('MCMC', MCMC), ('Laplace', LAPLACE)):
        source = root(dataset) / 'posterior'
        arrays[method] = [np.load(source / f'mesh_{field}.npy',
                                 mmap_mode='r')
                          for field in ('mu', 'logsigma')]
        xi[method] = np.load(source / 'xi_samples.npy')
        shape = (*xi[method].shape, size)
        cache[method] = np.lib.format.open_memmap(
            folder / f'{method.lower()}_z100.npy', mode='w+',
            dtype='float64', shape=shape)
        regional[method] = {
            'mean': np.zeros((*shape[:2], len(REGIONS))),
            'max': np.full((*shape[:2], len(REGIONS)), -np.inf)}
    exact = pd.read_csv(LAPLACE(dataset) / 'station_posterior_means.csv')
    geometry_rows, bin_rows, interval_rows = [], [], []
    for start in range(0, size, chunk):
        stop = min(start + chunk, size)
        ids = interpolation.vertices[start:stop]
        weights = interpolation.weights[start:stop]
        draws = {}
        for method in arrays:
            mu, eta = [np.sum(a[..., ids] * weights, axis=-1)
                       for a in arrays[method]]
            draws[method] = dict(mu=mu, eta=eta)
            for period in (10, 100):
                draws[method][f'z{period}'] = return_level(
                    mu, eta, xi[method][..., None], period)
            z = draws[method]['z100']
            cache[method][..., start:stop] = z
            for r, members in enumerate(regions.values()):
                local = members[(members >= start) & (members < stop)]
                if len(local):
                    local = local - start
                    regional[method]['mean'][..., r] += z[..., local].sum(-1)
                    regional[method]['max'][..., r] = np.maximum(
                        regional[method]['max'][..., r],
                        z[..., local].max(-1))
        m, lap = draws['MCMC'], draws['Laplace']
        flat_mu = m['mu'].reshape(25000, -1)
        flat_eta = m['eta'].reshape(25000, -1)
        cuts = np.quantile(flat_eta, [.25, .5, .75], axis=0).T
        m_count, m_sd = bin_spread(flat_mu, flat_eta, cuts)
        l_count, l_sd = bin_spread(lap['mu'][0], lap['eta'][0], cuts)
        f = m_sd[3] / m_sd[0]
        f_l = l_sd[3] / l_sd[0]
        chain_f = np.stack([
            (lambda sd: sd[3] / sd[0])(
                bin_spread(m['mu'][c], m['eta'][c], cuts)[1])
            for c in range(5)])
        sd_m = flat_mu.std(axis=0, ddof=1)
        sd_l = exact.mu_sd.to_numpy()[start:stop]
        chain_ratio = sd_l / m['mu'].std(axis=1, ddof=1)
        for local, station in enumerate(range(start, stop)):
            row = dict(station=station, funnel_mcmc=f[local],
                       funnel_laplace=f_l[local],
                       funnel_chain_mcse=chain_f[:, local].std(ddof=1)
                       / np.sqrt(5), sd_ratio=sd_l[local] / sd_m[local],
                       sd_ratio_draw=lap['mu'][0, :, local].std(ddof=1)
                       / sd_m[local],
                       sd_ratio_chain_mcse=chain_ratio[:, local].std(ddof=1)
                       / np.sqrt(5),
                       laplace_eta_sd=exact.logsigma_sd.iloc[station],
                       min_laplace_bin_count=int(l_count[:, local].min()))
            for k in range(3):
                row[f'eta_cut{k + 1}'] = cuts[local, k]
            for c in range(5):
                row[f'funnel_chain{c + 1}'] = chain_f[c, local]
            geometry_rows.append(row)
            for method, counts, sd in (('MCMC', m_count, m_sd),
                                       ('Laplace', l_count, l_sd)):
                for group in range(4):
                    bin_rows.append(dict(
                        station=station, method=method, bin=group + 1,
                        count=int(counts[group, local]),
                        conditional_mu_sd=sd[group, local],
                        lower=(-np.inf if group == 0 else
                               cuts[local, group - 1]),
                        upper=(np.inf if group == 3 else
                               cuts[local, group])))
        for quantity in ('mu', 'eta', 'z10', 'z100'):
            metrics = interval_metrics(m[quantity], lap[quantity][0])
            for local, station in enumerate(range(start, stop)):
                interval_rows.append(dict(
                    station=station, quantity=quantity,
                    **{name: values[local] for name, values
                       in metrics.items()}))
        if start % (chunk * 20) == 0:
            print(f'{dataset}: processed {stop}/{size} stations', flush=True)
    for method in cache:
        cache[method].flush()
        for r, members in enumerate(regions.values()):
            regional[method]['mean'][..., r] /= len(members)
    np.savez(folder / 'regional_draws.npz', **{
        f'{method.lower()}_{kind}': value
        for method, results in regional.items()
        for kind, value in results.items()})
    meta = info.reset_index(names='station')
    geometry = pd.DataFrame(geometry_rows).merge(meta, on='station')
    geometry.to_csv(folder / 'geometry.csv', index=False)
    pd.DataFrame(bin_rows).to_csv(folder / 'conditional_sd.csv', index=False)
    intervals = pd.DataFrame(interval_rows).merge(meta, on='station')
    intervals.to_csv(folder / 'intervals.csv', index=False)
    write_json(folder / 'draw_processing.json', dict(
        elapsed_s=time.perf_counter() - started, stations=size,
        mcmc_shape=list(xi['MCMC'].shape),
        laplace_shape=list(xi['Laplace'].shape), regions={
            name: len(members) for name, members in regions.items()},
        minimum_laplace_bin_count=int(geometry.min_laplace_bin_count.min())))
    print(f'{dataset}: draws complete in {time.perf_counter()-started:.1f}s',
          flush=True)


def block_resamples(groups, replicates=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in unique]
    for _ in range(replicates):
        selected = rng.integers(0, len(unique), len(unique))
        yield np.concatenate([members[i] for i in selected])


def geometry_summary():
    rows, cohorts, flags = [], [], []
    for dataset in DATASETS:
        table = pd.read_csv(BASE / dataset / 'geometry.csv')
        xy = table[['easting_km', 'northing_km']].to_numpy()
        side = 200 if dataset == 'UK' else 600
        groups = spatial_groups(xy, side=side)
        x, y = np.log(table.funnel_mcmc), np.log(table.sd_ratio)
        bootstrap, contrasts = [], []
        for ids in block_resamples(groups):
            subset = table.iloc[ids]
            bootstrap.append(float(spearmanr(x.iloc[ids], y.iloc[ids])[0]))
            a = subset.loc[subset.sd_ratio < .9, 'funnel_mcmc']
            b = subset.loc[subset.sd_ratio.between(.95, 1.05,
                                                  inclusive='neither'),
                           'funnel_mcmc']
            if len(a) and len(b):
                contrasts.append(float(a.median() - b.median()))
        low, high = np.quantile(bootstrap, [.025, .975])
        rows.append(dict(dataset=dataset, stations=len(table),
                         spatial_blocks=len(np.unique(groups)),
                         block_side_km=side,
                         spearman=float(spearmanr(x, y)[0]),
                         block_bootstrap_low=low,
                         block_bootstrap_high=high,
                         median_funnel=table.funnel_mcmc.median(),
                         max_funnel=table.funnel_mcmc.max(),
                         laplace_funnel_median=table.funnel_laplace.median(),
                         min_laplace_bin=table.min_laplace_bin_count.min(),
                         empirical_sd_flag_changes=int(
                             ((table.sd_ratio < .9)
                              != (table.sd_ratio_draw < .9)).sum()),
                         median_contrast_bootstrap_low=(
                             float(np.quantile(contrasts, .025))
                             if contrasts else None),
                         median_contrast_bootstrap_high=(
                             float(np.quantile(contrasts, .975))
                             if contrasts else None),
                         contrast_valid_resamples=len(contrasts)))
        for name, mask in (
                ('SD ratio <0.90', table.sd_ratio < .9),
                ('0.95 < SD ratio <1.05',
                 table.sd_ratio.between(.95, 1.05, inclusive='neither'))):
            values = table.loc[mask, 'funnel_mcmc']
            cohorts.append(dict(dataset=dataset, group=name, n=len(values),
                                median=values.median(),
                                q25=values.quantile(.25),
                                q75=values.quantile(.75)))
        intervals = pd.read_csv(BASE / dataset / 'intervals.csv')
        for quantity, subset in intervals.groupby('quantity', sort=False):
            for name, mask, robust in (
                    ('content_below_0.90', subset.content < .9,
                     subset.content + 2.776 * subset.content_mcse < .9),
                    ('upper_above_0.05', subset.upper_probability > .05,
                     subset.upper_probability - 2.776
                     * subset.upper_mcse > .05),
                    ('endpoint_below_minus_0.15',
                     subset.endpoint_relative_error < -.15, None)):
                if name.startswith('endpoint') and quantity != 'z100':
                    continue
                flags.append(dict(
                    dataset=dataset, quantity=quantity, criterion=name,
                    flagged=int(mask.sum()), stations=len(subset),
                    percent=100 * mask.mean(),
                    flagged_beyond_mcmc_95_band=(int(robust.sum())
                                                 if robust is not None
                                                 else None),
                    median=subset[{
                        'content_below_0.90': 'content',
                        'upper_above_0.05': 'upper_probability',
                        'endpoint_below_minus_0.15':
                        'endpoint_relative_error'}[name]].median()))
    pd.DataFrame(rows).to_csv(BASE / 'geometry_summary.csv', index=False)
    pd.DataFrame(cohorts).to_csv(BASE / 'funnel_cohorts.csv', index=False)
    pd.DataFrame(flags).to_csv(BASE / 'interval_flags.csv', index=False)
    table = pd.read_csv(BASE / 'Canada/geometry.csv')
    intervals = pd.read_csv(BASE / 'Canada/intervals.csv')
    z = intervals.loc[intervals.quantity == 'z100'].set_index('station')
    # Illustrative control: n=3 and all predeclared agreement conditions.
    eligible = table.loc[(table.n_observations == 3)
                         & table.sd_ratio.between(.95, 1.05)].copy()
    eligible['upper'] = z.loc[eligible.station, 'upper_probability'].to_numpy()
    eligible['content'] = z.loc[eligible.station, 'content'].to_numpy()
    eligible = eligible.loc[eligible.upper.between(.02, .03)
                            & eligible.content.between(.94, .96)]
    exact_control = bool(len(eligible))
    if exact_control:
        control = int(eligible.sort_values('station').station.iloc[0])
    else:
        candidates = table.loc[table.n_observations == 3].copy()
        if not len(candidates):
            raise ValueError('No three-observation Canadian station exists')
        candidates['control_score'] = (
            abs(np.log(candidates.sd_ratio)) / .05
            + abs(z.loc[candidates.station, 'upper_probability'].to_numpy()
                  - .025) / .005
            + abs(z.loc[candidates.station, 'content'].to_numpy() - .95)
            / .01)
        control = int(candidates.sort_values(['control_score', 'station'])
                      .station.iloc[0])
    selections = [('Canada', 667), ('Canada', 649), ('UK', 0),
                  ('Canada', control)]
    selected = []
    for dataset, station in selections:
        info = stations_for(dataset).iloc[station]
        selected.append(dict(dataset=dataset, station=station,
                             station_name=info.station_name,
                             n_observations=int(info.n_observations)))
    write_json(BASE / 'selected_stations.json', dict(
        stations=selected,
        control_rule=('First station in finalized ordering with n=3, '
                      '.95<=R_mu<=1.05, .02<=U(z100)<=.03 and '
                      '.94<=C(z100)<=.96; selected for illustration only'),
        eligible_controls=len(eligible),
        exact_control_criteria_met=exact_control,
        fallback_rule=('If none qualify, minimize |log R_mu|/.05 '
                       '+ |U-.025|/.005 + |C-.95|/.01 among n=3 stations; '
                       'ties use finalized station order. This fallback '
                       'is an illustration, not a confirmed agreement case.')))


def design_predictors(dataset):
    table = pd.read_csv(BASE / dataset / 'geometry.csv')
    xy = table[['easting_km', 'northing_km']].to_numpy()
    keys = pd.read_csv(LAPLACE(dataset) / 'key_parameter_summary.csv')
    rho = float(keys.iloc[0]['mean'])
    counts = table.n_observations.to_numpy()
    proxy = np.empty(len(table))
    for start in range(0, len(table), 256):
        stop = min(start + 256, len(table))
        distances = distance.cdist(xy[start:stop], xy)
        proxy[start:stop] = np.exp(-distances / rho) @ counts
        proxy[start:stop] -= counts[start:stop]
    nearest = cKDTree(xy).query(xy, k=2)[0][:, 1]
    table['spatial_information_proxy'] = proxy
    table['nearest_distance_km'] = nearest
    table['rho_mu_laplace_mean_km'] = rho
    table['spatial_block'] = spatial_groups(xy)
    table['y_mu'] = (table.sd_ratio < .9).astype(int)
    tail = pd.read_csv(BASE / dataset / 'intervals.csv')
    tail = tail.loc[tail.quantity == 'z100'].sort_values('station')
    table['upper_z100'] = tail.upper_probability.to_numpy()
    table['upper_z100_mcse'] = tail.upper_mcse.to_numpy()
    table['y_z100'] = (table.upper_z100 > .05).astype(int)
    table.to_csv(BASE / dataset / 'predictors.csv', index=False)
    return table


def design_matrix(table):
    # All transforms are predetermined and use Laplace/design data only.
    return np.column_stack((np.log1p(table.n_observations),
                            np.log(table.laplace_eta_sd),
                            np.log1p(table.spatial_information_proxy),
                            np.log1p(table.nearest_distance_km)))


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1, l1_ratio=0, solver='lbfgs', max_iter=2000))


def predict_risk(X, y, target):
    if np.unique(y).size < 2:
        return np.full(len(target), float(y[0])), None
    fit = classifier().fit(X, y)
    return fit.predict_proba(target)[:, 1], fit


def rank_metrics(y, probability):
    order = np.argsort(-probability, kind='stable')
    positives = int(y.sum())
    precision, recall, _ = precision_recall_curve(y, probability)
    result = dict(stations=len(y), failures=positives,
                  prevalence=float(np.mean(y)),
                  pr_auc_trapezoid=(float(auc(recall, precision))
                                    if positives else np.nan),
                  average_precision=float(average_precision_score(
                      y, probability)) if positives else np.nan)
    for percent in (5, 10):
        count = int(np.ceil(percent / 100 * len(y)))
        cutoff = probability[order[count - 1]]
        strict, tied = probability > cutoff, probability == cutoff
        slots = count - int(strict.sum())
        captured = float(y[strict].sum() + slots * y[tied].mean())
        result[f'top{percent}_flagged'] = count
        result[f'top{percent}_captured'] = captured
        result[f'top{percent}_recall'] = (captured / positives
                                         if positives else np.nan)
        result[f'top{percent}_precision'] = captured / count
    return result


def prediction_analysis():
    tables = {dataset: design_predictors(dataset) for dataset in DATASETS}
    canada, uk = tables['Canada'], tables['UK']
    X, X_uk = design_matrix(canada), design_matrix(uk)
    xy = canada[['easting_km', 'northing_km']].to_numpy()
    results, fold_rows, prediction_rows, curve_rows = [], [], [], []
    external, coefficients = [], []
    variants = (('primary', 0, 100), ('no_buffer', 0, 0),
                ('shifted_grid', 300, 100))
    for variant, offset, buffer in variants:
        groups = spatial_groups(xy, offset)
        splitter = GroupKFold(5, shuffle=True, random_state=SEED)
        splits = []
        for fold, (train, test) in enumerate(splitter.split(X, groups=groups)):
            separation = cKDTree(xy[test]).query(xy[train])[0]
            train = train[separation >= buffer]
            splits.append((train, test))
            for station in test:
                fold_rows.append(dict(variant=variant, station=int(station),
                                      fold=fold + 1,
                                      spatial_block=int(groups[station])))
        for outcome in ('y_mu', 'y_z100'):
            y = canada[outcome].to_numpy()
            for model_name, cols in (('A_record_only', [0]),
                                      ('B_all_four', [0, 1, 2, 3])):
                probability = np.full(len(y), np.nan)
                for fold, (train, test) in enumerate(splits):
                    probability[test], _ = predict_risk(
                        X[train][:, cols], y[train], X[test][:, cols])
                    metrics = rank_metrics(y[test], probability[test])
                    results.append(dict(
                        variant=variant, outcome=outcome, model=model_name,
                        evaluation=f'fold{fold + 1}', train=len(train),
                        train_failures=int(y[train].sum()),
                        min_train_test_distance_km=float(cKDTree(
                            xy[test]).query(xy[train])[0].min()), **metrics))
                    if set(groups[train]) & set(groups[test]):
                        raise ValueError('Spatial group leakage')
                if not np.isfinite(probability).all():
                    raise ValueError('Missing OOF predictions')
                summary = dict(variant=variant, outcome=outcome,
                               model=model_name, evaluation='pooled_OOF',
                               **rank_metrics(y, probability))
                if variant == 'primary':
                    bootstrap = []
                    for ids in block_resamples(groups):
                        if y[ids].sum():
                            bootstrap.append(rank_metrics(
                                y[ids], probability[ids]))
                    for metric in ('average_precision', 'top5_recall',
                                    'top10_recall'):
                        low, high = (np.quantile(
                            [r[metric] for r in bootstrap], [.025, .975])
                            if bootstrap else (np.nan, np.nan))
                        summary[f'{metric}_block_low'] = low
                        summary[f'{metric}_block_high'] = high
                    precision, recall, _ = precision_recall_curve(y,
                                                                  probability)
                    curve_rows.extend(dict(outcome=outcome, model=model_name,
                                           precision=p, recall=r)
                                      for p, r in zip(precision, recall))
                    risk_uk, fit = predict_risk(X[:, cols], y, X_uk[:, cols])
                    external.append(dict(
                        outcome=outcome, model=model_name,
                        **rank_metrics(uk[outcome].to_numpy(), risk_uk)))
                    uk[f'risk_{outcome}_{model_name}'] = risk_uk
                    fitted = (fit.named_steps['logisticregression']
                              if fit is not None else None)
                    coefs = fitted.coef_[0] if fitted is not None else (
                        np.full(len(cols), np.nan))
                    for feature, coef in zip(np.array([
                            'log1p_n', 'log_eta_sd', 'log1p_spatial_proxy',
                            'log1p_nearest_km'])[cols], coefs):
                        coefficients.append(dict(outcome=outcome,
                                                 model=model_name,
                                                 feature=feature,
                                                 coefficient=coef))
                results.append(summary)
                prediction_rows.extend(dict(
                    variant=variant, outcome=outcome, model=model_name,
                    station=i, actual=int(y[i]), risk=probability[i])
                    for i in range(len(y)))
                print(f'Prediction {variant} {outcome} {model_name}: '
                      f'AP={summary["average_precision"]:.3f}, '
                      f'top10 recall={summary["top10_recall"]:.3f}',
                      flush=True)
    for name, rows in (('prediction_metrics', results),
                       ('cv_folds', fold_rows),
                       ('oof_predictions', prediction_rows),
                       ('precision_recall', curve_rows),
                       ('uk_external_metrics', external),
                       ('classifier_coefficients', coefficients)):
        pd.DataFrame(rows).to_csv(BASE / f'{name}.csv', index=False)
    uk.to_csv(BASE / 'UK/external_predictions.csv', index=False)
    quintile = pd.qcut(canada.laplace_eta_sd, 5, labels=False)
    record = pd.cut(canada.n_observations, [0, 5, 15, 30],
                    labels=['1-5', '6-15', '16-30'])
    heat = canada.assign(uncertainty_quintile=quintile + 1,
                          record_category=record)
    heat = heat.groupby(['uncertainty_quintile', 'record_category'],
                        observed=False).agg(
                            stations=('y_mu', 'size'),
                            failures=('y_mu', 'sum'),
                            eta_sd_min=('laplace_eta_sd', 'min'),
                            eta_sd_max=('laplace_eta_sd', 'max')).reset_index()
    heat['failure_percent'] = 100 * heat.failures / heat.stations
    heat.to_csv(BASE / 'failure_heatmap.csv', index=False)


def regional_analysis(dataset):
    saved = np.load(BASE / dataset / 'regional_draws.npz')
    rows, diagnostics, tails = [], [], []
    seconds = json.loads((MCMC(dataset) / 'timing.json').read_text())[
        'sampling_s']
    for kind in ('mean', 'max'):
        m, lap = saved[f'mcmc_{kind}'], saved[f'laplace_{kind}']
        metrics = interval_metrics(m, lap[0])
        diag = field_diagnostics(m, f'regional_{kind}', seconds)
        diag['dataset'], diag['kind'] = dataset, kind
        diag['region'] = REGIONS
        diagnostics.extend(diag.to_dict('records'))
        q90 = np.quantile(lap, .9, axis=(0, 1))
        above = m > q90
        mcse = mean_mcse(above)
        diagnostic = field_diagnostics(above.astype(float),
                                       f'regional_{kind}_tail', seconds)
        for r, region in enumerate(REGIONS):
            row = dict(dataset=dataset, kind=kind, region=region,
                       **{name: value[r] for name, value in metrics.items()})
            row['sd_ratio'] = row['laplace_draw_sd'] / row['mcmc_sd']
            rows.append(row)
            tails.append(dict(
                dataset=dataset, kind=kind, region=region,
                laplace_q90=q90[r],
                mcmc_upper_probability=above[..., r].mean(),
                mcmc_mcse=mcse['mcse'][r],
                arviz_mcse=diagnostic.mcse_mean.iloc[r],
                indicator_rhat=diagnostic.rhat.iloc[r],
                indicator_ess_bulk=diagnostic.ess_bulk.iloc[r]))
    pd.DataFrame(rows).to_csv(BASE / dataset / 'regional_summary.csv',
                              index=False)
    pd.DataFrame(tails).to_csv(BASE / dataset / 'regional_tails.csv',
                               index=False)
    pd.DataFrame(diagnostics).to_csv(
        BASE / dataset / 'regional_diagnostics.csv', index=False)


def stratified_pairs(xy, rho, target=3000):
    """Uniform pair reservoir in each distance stratum, without duplicates."""
    edges = np.array([0, .25, .5, 1, 2, 4, 8, np.inf])
    rng = np.random.default_rng(SEED)
    per_bin = int(np.ceil(target / (len(edges) - 1)))
    reservoirs = [([], []) for _ in range(len(edges) - 1)]
    available = np.zeros(len(edges) - 1, dtype=int)
    for i in range(len(xy) - 1):
        js = np.arange(i + 1, len(xy))
        distances = np.linalg.norm(xy[js] - xy[i], axis=1) / rho
        groups = np.searchsorted(edges, distances, side='right') - 1
        for group in range(len(edges) - 1):
            chosen = js[groups == group]
            if not len(chosen):
                continue
            available[group] += len(chosen)
            priority = rng.random(len(chosen))
            pairs = np.column_stack((np.full(len(chosen), i), chosen))
            old_p, old_pairs = reservoirs[group]
            priority = np.concatenate((old_p, priority))
            pairs = (np.concatenate((old_pairs, pairs)) if len(old_pairs)
                     else pairs)
            ids = np.argpartition(priority, min(per_bin, len(priority)) - 1)
            ids = ids[:per_bin]
            reservoirs[group] = priority[ids], pairs[ids]
    selected = [value[1] for value in reservoirs if len(value[1])]
    pairs = np.concatenate(selected)
    # At most six excess pairs from equal allocation; keep seeded subsample.
    if len(pairs) > target:
        pairs = pairs[rng.choice(len(pairs), target, replace=False)]
    return pairs, edges, available


def correlations(values, pairs):
    result = np.empty(len(pairs))
    chain_results = np.empty((values.shape[0], len(pairs)))
    for start in range(0, len(pairs), 32):
        stop = min(start + 32, len(pairs))
        a = np.asarray(values[..., pairs[start:stop, 0]])
        b = np.asarray(values[..., pairs[start:stop, 1]])
        a -= a.mean(axis=(0, 1))
        b -= b.mean(axis=(0, 1))
        result[start:stop] = ((a * b).sum(axis=(0, 1))
                              / np.sqrt((a * a).sum(axis=(0, 1))
                                        * (b * b).sum(axis=(0, 1))))
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        chain_results[:, start:stop] = (
            (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1)
                                          * (b * b).sum(axis=1)))
    return result, chain_results


def dependence_analysis(dataset):
    folder = BASE / dataset
    table = pd.read_csv(folder / 'predictors.csv')
    xy = table[['easting_km', 'northing_km']].to_numpy()
    rho = table.rho_mu_laplace_mean_km.iloc[0]
    pairs, edges, available = stratified_pairs(xy, rho)
    sep = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    correlations_by_method = {}
    for method in ('mcmc', 'laplace'):
        values = np.load(folder / f'{method}_z100.npy', mmap_mode='r')
        if method == 'laplace':
            values = values.reshape(5, 5000, -1)
        correlations_by_method[method] = correlations(values, pairs)
    m, chain_m = correlations_by_method['mcmc']
    lap, batch_l = correlations_by_method['laplace']
    se_m = chain_m.std(0, ddof=1) / np.sqrt(5)
    se_l = batch_l.std(0, ddof=1) / np.sqrt(5)
    result = pd.DataFrame(dict(
        station_a=pairs[:, 0], station_b=pairs[:, 1], distance_km=sep,
        distance_over_range=sep / rho, correlation_mcmc=m,
        correlation_laplace=lap, correlation_error=lap - m,
        correlation_mcmc_chain_mcse=se_m,
        correlation_laplace_batch_mcse=se_l,
        correlation_error_mcse=np.hypot(se_m, se_l)))
    result.to_csv(folder / 'spatial_pairs.csv', index=False)
    groups = np.searchsorted(edges, sep / rho, side='right') - 1
    summary = []
    for i in range(len(edges) - 1):
        subset = result.loc[groups == i]
        summary.append(dict(
            distance_bin=i, range_lower=edges[i], range_upper=edges[i + 1],
            all_pairs=int(available[i]), sampled_pairs=len(subset),
            distance_median=subset.distance_over_range.median(),
            mcmc_correlation_median=subset.correlation_mcmc.median(),
            laplace_correlation_median=subset.correlation_laplace.median(),
            error_median=subset.correlation_error.median(),
            error_q05=subset.correlation_error.quantile(.05),
            error_q95=subset.correlation_error.quantile(.95)))
    pd.DataFrame(summary).to_csv(folder / 'spatial_pair_summary.csv',
                                 index=False)
    regional_analysis(dataset)
    print(f'{dataset}: spatial pairs and regional summaries complete',
          flush=True)


def manifest():
    files = []
    for dataset in DATASETS:
        paths = [ROOT / 'finalized_meshes' / dataset / name
                 for name in ('mesh.npz', 'stations.csv')]
        for root in (MCMC, LAPLACE):
            paths.extend(root(dataset) / name for name in
                         ('input_audit.json', 'summary.json',
                          'posterior/metadata.json'))
            paths.extend(root(dataset) / 'posterior' / name for name in
                         ('mesh_mu.npy', 'mesh_logsigma.npy',
                          'xi_samples.npy', 'hyper_samples.npy'))
        for path in paths:
            if not path.exists():
                continue
            digest = hashlib.sha256()
            with path.open('rb') as source:
                for block in iter(lambda: source.read(8 * 1024 ** 2), b''):
                    digest.update(block)
            files.append(dict(path=str(path.relative_to(ROOT)),
                              bytes=path.stat().st_size,
                              sha256=digest.hexdigest()))
    write_json(BASE / 'input_manifest.json', files)


def protocol():
    write_json(BASE / 'protocol.json', dict(
        seed=SEED, posterior_refitting=False,
        mcmc='LR-SOL ASIS, five chains x 5000 retained draws',
        laplace='Saved JAXSpatialGEV, 25000 independent joint draws',
        geometry='MCMC eta quartiles; same boundaries for both methods',
        sd_ratio=('Analytic Laplace location SD / empirical MCMC location '
                  'SD, matching original report; empirical sensitivity saved'),
        intervals='Empirical .025 and .975 quantiles for both methods',
        mcse=('Maximum of five-chain mean SE and within-chain '
              'nonoverlapping batch-250 SE; batch100/500 sensitivity saved. '
              'Endpoint-conditional MCMC MCSE. Laplace order-statistic '
              'endpoint uncertainty separately saved. 2.776*MCSE bands '
              'use t(4) conservatively, not exact confidence guarantees.'),
        flags=dict(content=.90, upper_probability=.05,
                   upper_endpoint_relative_error=-.15),
        spatial_bootstrap=('1000 occupied-tile resamples; 600km Canada '
                           '(47 tiles), 200km UK (19 tiles; 600km gives only '
                           '3). Descriptive intervals, no iid p values'),
        classifier=('L2 logistic C=1, unweighted classes, train-fold '
                    'standardization; fixed log transforms; no tuning'),
        cv=('5-fold seeded shuffled GroupKFold on 600km tiles; primary '
            'excludes training stations within 100km of held-out stations; '
            'sensitivities remove buffer or shift grid by 300km'),
        predictors=('log1p(record count), log(Laplace eta SD), '
                    'log1p(proximity count), log1p(nearest km)'),
        distance=('Euclidean km in the finalized projection; spatial '
                  'proxy uses analytic Laplace mean rho_mu'),
        regions=('Stable latitude sort into equal-count thirds; '
                 'northernmost ceil(10%); station weighted and overlapping'),
        pairs=('3000 unique pairs per country, equal allocation across '
               'd/rho_mu bins 0,.25,.5,1,2,4,8,infinity; uniform within bin'),
        correlation_bands=('5th-95th percentiles across sampled pairs; '
                           'descriptive heterogeneity, not confidence bands')))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['draws', 'geometry', 'prediction',
                                        'joint', 'manifest', 'all'])
    args = parser.parse_args()
    if args.stage in ('draws', 'all'):
        protocol()
    if args.stage in ('draws', 'all'):
        for dataset in DATASETS:
            process_draws(dataset)
    if args.stage in ('geometry', 'all'):
        geometry_summary()
    if args.stage in ('prediction', 'all'):
        prediction_analysis()
    if args.stage in ('joint', 'all'):
        for dataset in DATASETS:
            dependence_analysis(dataset)
    if args.stage in ('manifest', 'all'):
        manifest()


if __name__ == '__main__':
    main()
