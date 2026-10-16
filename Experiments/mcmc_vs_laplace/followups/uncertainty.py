"""Monte Carlo uncertainty and consistency summaries for the new fits."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

import numpy as np
import pandas as pd

from mcmc_vs_laplace.followups import analyze
from common import field_diagnostics, finite_stat, write_json
from mcmc_vs_laplace.plots import station_draws

BASE = Path(__file__).resolve().parent


def quantile_uncertainty(dataset):
    folder = BASE / dataset
    m = np.load(folder / 'mcmc_z100.npy', mmap_mode='r')
    lap = np.load(folder / 'laplace_z100.npy', mmap_mode='r')
    rows = []
    for start in range(0, m.shape[-1], 24):
        stop = min(start + 24, m.shape[-1])
        values, other = np.asarray(m[..., start:stop]), lap[0, :, start:stop]
        q_m, q_l = [np.quantile(a, .975, axis=0) for a in
                    (values.reshape(25000, -1), other)]
        leave = np.array([np.quantile(np.delete(values, c, axis=0), .975,
                                      axis=(0, 1)) for c in range(5)])
        errors = q_l / leave - 1
        m_se = np.sqrt(.8 * np.sum((errors - errors.mean(0)) ** 2, axis=0))
        p_se = np.sqrt(.975 * .025 / 25000)
        q_bounds = np.quantile(other, [.975 - p_se, .975 + p_se], axis=0)
        l_se = (q_bounds[1] - q_bounds[0]) / (2 * q_m)
        for local, station in enumerate(range(start, stop)):
            rows.append(dict(
                station=station, endpoint_error=q_l[local] / q_m[local] - 1,
                mcmc_chain_jackknife_mcse=m_se[local],
                laplace_endpoint_mcse=l_se[local],
                combined_mcse=np.hypot(m_se[local], l_se[local])))
    table = pd.DataFrame(rows)
    table.to_csv(folder / 'endpoint_uncertainty.csv', index=False)
    return table


def regional_decomposition(dataset):
    folder = BASE / dataset
    saved = np.load(folder / 'regional_draws.npz')
    members = pd.read_csv(folder / 'region_members.csv')
    intervals = pd.read_csv(folder / 'intervals.csv').query(
        'quantity == "z100"').set_index('station')
    summary = pd.read_csv(folder / 'regional_summary.csv')
    rows = []
    for kind in ('mean', 'max'):
        m, lap = saved[f'mcmc_{kind}'], saved[f'laplace_{kind}']
        for r, region in enumerate(analyze.REGIONS):
            a, b = m[..., r], lap[..., r]
            shift = a.mean() - b.mean()
            low, high = np.quantile(b + shift, [.025, .975])
            indicators = ((a >= low) & (a <= high))[..., None]
            ids = members.loc[members.region == region, 'station']
            row = dict(
                dataset=dataset, kind=kind, region=region, stations=len(ids),
                mean_difference_l_minus_m=-shift,
                standardized_mean_difference=-shift / a.std(ddof=1),
                recentered_content=indicators.mean(),
                recentered_content_mcse=analyze.mean_mcse(indicators)[
                    'mcse'][0])
            if kind == 'mean':
                for method, column, values in (
                        ('mcmc', 'mcmc_sd', a),
                        ('laplace', 'laplace_draw_sd', b)):
                    independent_variance = (intervals.loc[ids, column] ** 2
                                            ).sum() / len(ids) ** 2
                    variance = values.var(ddof=1)
                    row[f'{method}_mean_variance'] = variance
                    row[f'{method}_independent_variance'] = (
                        independent_variance)
                    row[f'{method}_covariance_contribution'] = (
                        variance - independent_variance)
                direct_mean = intervals.loc[ids, 'mcmc_mean'].mean()
                if not np.isclose(a.mean(), direct_mean, atol=1e-10):
                    raise ValueError('Regional mean disagrees with stations')
            rows.append(row)
            old = summary.loc[(summary.kind == kind)
                               & (summary.region == region)].iloc[0]
            if not np.isclose(old.mcmc_mean, a.mean(), atol=1e-10):
                raise ValueError('Regional saved summaries do not reproduce')
    pd.DataFrame(rows).to_csv(folder / 'regional_decomposition.csv',
                              index=False)


def selected_checks():
    selections = json.loads((BASE / 'selected_stations.json').read_text())[
        'stations']
    diagnostics, spreads, selected_rows = [], [], []
    for info in selections:
        dataset, station = info['dataset'], info['station']
        m, lap = [station_draws(folder, dataset, station)
                  for folder in (analyze.MCMC, analyze.LAPLACE)]
        for method, original in (('mcmc', m), ('laplace', lap)):
            cached = np.load(BASE / dataset / f'{method}_z100.npy',
                             mmap_mode='r')[..., station]
            assert np.allclose(cached, original['z100'], atol=1e-12,
                               rtol=1e-12)
        intervals = pd.read_csv(BASE / dataset / 'intervals.csv')
        for field, quantity in (('mu', 'mu'), ('logsigma', 'eta'),
                                ('z100', 'z100')):
            values = m[field]
            low, high = np.quantile(lap[field], [.025, .975])
            indicators = np.stack(((values >= low) & (values <= high),
                                    values > high), axis=-1).astype(float)
            result = field_diagnostics(indicators, quantity, 1)
            result['diagnostic'] = ['interval_content', 'upper_probability']
            for name, value in info.items():
                result[name] = value
            result['quantity'] = quantity
            diagnostics.extend(result.to_dict('records'))
            old = intervals.loc[(intervals.station == station)
                                 & (intervals.quantity == quantity)].iloc[0]
            if not np.isclose(old.content, indicators[..., 0].mean()):
                raise ValueError('Selected station content mismatch')
            selected_rows.append(dict(**info, **old.drop(labels=[
                name for name in info if name in old.index]).to_dict()))
        cuts = np.quantile(m['logsigma'], [.25, .5, .75])
        chain_spreads = np.array([
            analyze.bin_spread(m['mu'][c, :, None],
                               m['logsigma'][c, :, None], cuts[None, :])[1]
            for c in range(5)])[:, :, 0]
        for group in range(4):
            spreads.append(dict(
                **info, bin=group + 1,
                conditional_sd_chain_mcse=chain_spreads[:, group].std(
                    ddof=1) / np.sqrt(5)))
    pd.DataFrame(diagnostics).to_csv(
        BASE / 'selected_indicator_diagnostics.csv', index=False)
    pd.DataFrame(spreads).to_csv(BASE / 'selected_bin_uncertainty.csv',
                                index=False)
    pd.DataFrame(selected_rows).to_csv(BASE / 'selected_intervals.csv',
                                      index=False)


def main():
    checks, flag_rows, screen_rows, geographic_rows = [], [], [], []
    for dataset in analyze.DATASETS:
        folder = BASE / dataset
        geometry = pd.read_csv(folder / 'geometry.csv')
        bins = pd.read_csv(folder / 'conditional_sd.csv')
        m, lap = [bins.loc[bins.method == method].sort_values(
            ['station', 'bin']) for method in ('MCMC', 'Laplace')]
        assert np.array_equal(m.lower, lap.lower)
        assert np.array_equal(m.upper, lap.upper)
        assert (m.groupby('station')['count'].sum() == 25000).all()
        assert (lap.groupby('station')['count'].sum() == 25000).all()
        assert (lap['count'] >= 2).all()
        checks.append(dict(dataset=dataset, test='shared_bins_and_counts',
                           passed=True, min_mcmc_bin=int(m['count'].min()),
                           max_mcmc_bin=int(m['count'].max()),
                           min_laplace_bin=int(lap['count'].min()),
                           laplace_bins_at_least_200=bool(
                               (lap['count'] >= 200).all())))
        pairs = pd.read_csv(folder / 'spatial_pairs.csv')
        assert len(pairs) == 3000
        assert not pairs.duplicated(['station_a', 'station_b']).any()
        assert (pairs.station_a < pairs.station_b).all()
        values_m = np.load(folder / 'mcmc_z100.npy', mmap_mode='r')
        values_l = np.load(folder / 'laplace_z100.npy', mmap_mode='r')
        for _, pair in pairs.iloc[[0, 1500, 2999]].iterrows():
            for name, values in (('mcmc', values_m), ('laplace', values_l)):
                a, b = int(pair.station_a), int(pair.station_b)
                direct = np.corrcoef(values[..., a].ravel(),
                                     values[..., b].ravel())[0, 1]
                assert np.isclose(pair[f'correlation_{name}'], direct,
                                  atol=1e-12)
        regions = analyze.membership(analyze.stations_for(dataset))
        saved = np.load(folder / 'regional_draws.npz')
        for region, ids in regions.items():
            r = analyze.REGIONS.index(region)
            for name, values in (('mcmc', values_m), ('laplace', values_l)):
                chain, draw = (2, 1234) if name == 'mcmc' else (0, 1234)
                direct = values[chain, draw, ids]
                assert np.isclose(direct.mean(), saved[f'{name}_mean'][
                    chain, draw, r], atol=1e-11)
                assert np.isclose(direct.max(), saved[f'{name}_max'][
                    chain, draw, r], atol=1e-11)
        checks.append(dict(dataset=dataset,
                           test='joint_draws_and_correlations', passed=True))
        intervals = pd.read_csv(folder / 'intervals.csv')
        for quantity, subset in intervals.groupby('quantity'):
            for metric, criterion, cutoff in (
                    ('content', 'less', .90), ('upper', 'greater', .05)):
                chain = subset[[f'{metric}_chain{c}' for c in range(1, 6)]]
                center = chain.mean(axis=1).to_numpy()
                leave = (5 * center[:, None] - chain.to_numpy()) / 4
                rates = ((leave < cutoff).mean(0) if criterion == 'less'
                         else (leave > cutoff).mean(0))
                flag_rows.append(dict(
                    dataset=dataset, quantity=quantity, metric=metric,
                    delete_one_chain_percent_min=100 * rates.min(),
                    delete_one_chain_percent_max=100 * rates.max(),
                    flag_percent_jackknife_mcse=100 * np.sqrt(
                        .8 * ((rates - rates.mean()) ** 2).sum())))
        endpoints = quantile_uncertainty(dataset)
        endpoint_flags = endpoints.endpoint_error < -.15
        checks.append(dict(
            dataset=dataset, test='upper_endpoint_mc_uncertainty', passed=True,
            flagged=int(endpoint_flags.sum()),
            beyond_combined_mc_band=int((endpoints.endpoint_error
                                        + 2.776 * endpoints.combined_mcse
                                        < -.15).sum())))
        table = pd.read_csv(folder / 'predictors.csv')
        members = pd.read_csv(folder / 'region_members.csv')
        for region, subset in members.groupby('region'):
            values = table.set_index('station').loc[subset.station]
            geographic_rows.append(dict(
                dataset=dataset, region=region, stations=len(values),
                mu_failures=int(values.y_mu.sum()),
                z100_failures=int(values.y_z100.sum()),
                z100_failure_percent=100 * values.y_z100.mean()))
        audit_m, audit_l = [json.loads((root(dataset) / 'input_audit.json'
                                       ).read_text())
                            for root in (analyze.MCMC, analyze.LAPLACE)]
        assert audit_m['model_fingerprint'] == audit_l['model_fingerprint']
        checks.append(dict(dataset=dataset, test='matched_model_fingerprint',
                           passed=True))
        for outcome in ('y_mu', 'y_z100'):
            screen_rows.append(dict(
                dataset=dataset, outcome=outcome, screening='eta_sd_only',
                **analyze.rank_metrics(table[outcome].to_numpy(),
                                        table.laplace_eta_sd.to_numpy())))
        regional_decomposition(dataset)
    pd.DataFrame(flag_rows).to_csv(BASE / 'flag_mc_sensitivity.csv',
                                   index=False)
    pd.DataFrame(screen_rows).to_csv(BASE / 'eta_only_screening.csv',
                                     index=False)
    pd.DataFrame(geographic_rows).to_csv(BASE / 'geographic_failures.csv',
                                         index=False)
    selected_checks()
    diagnostic = pd.read_csv(BASE / 'selected_indicator_diagnostics.csv')
    mixing = bool((diagnostic.rhat < 1.01).all()
                  and (diagnostic.ess_bulk >= 400).all()
                  and (diagnostic.ess_tail >= 400).all())
    checks.append(dict(test='selected_indicator_mixing', passed=mixing,
                       max_rhat=finite_stat(diagnostic.rhat, np.max),
                       min_bulk_ess=finite_stat(diagnostic.ess_bulk, np.min)))
    folds = pd.read_csv(BASE / 'cv_folds.csv')
    primary = folds.loc[folds.variant == 'primary']
    stations = len(analyze.stations_for('Canada'))
    assert primary.station.nunique() == stations and len(primary) == stations
    assert (primary.groupby('spatial_block').fold.nunique() == 1).all()
    metrics = pd.read_csv(BASE / 'prediction_metrics.csv')
    primary_metrics = metrics.loc[(metrics.variant == 'primary')
                                  & (metrics.evaluation != 'pooled_OOF')]
    assert (primary_metrics.min_train_test_distance_km >= 100).all()
    checks.append(dict(test='spatial_cv_groups_buffer_and_completeness',
                       passed=True, held_out_stations=stations, folds=5))
    write_json(BASE / 'analysis_checks.json', dict(
        checks=checks, all_passed=all(row['passed'] for row in checks)))
    analyze.protocol()
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == '__main__':
    main()
