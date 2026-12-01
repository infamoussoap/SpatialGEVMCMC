"""Check published summaries from the archived posterior analyses."""
from collections import Counter
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / 'reference'


def rows(path):
    with (ROOT / path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def check_times():
    expected = {'UK': ('13.23', '15.60', '0.509'),
                'France': ('41.92', '57.29', '0.536'),
                'Canada': ('222.15', '59.68', '0.502')}
    actual = {}
    for row in rows('runtime_summary.csv'):
        minutes = float(row['mcmc_sampler_total_s']) / 60
        mq = float(row['shared_l_mq_fit_s'])
        tmc = float(row['tmc_incremental_s'])
        actual[row['dataset']] = (f'{minutes:.2f}', f'{mq:.2f}', f'{tmc:.3f}')

    assert actual == expected
    print('Verified national fitting times at the published precision.')


def check_edinburgh():
    agreement = rows('edinburgh/agreement.csv')
    assert Counter(row['group'] for row in agreement) == {
        'station_mu': 1108, 'station_eta': 1108, 'station_z100': 1108,
        'hyperparameters': 15, 'regional_network': 8}
    assert all(float(row['holm_pvalue_all']) >= .05 for row in agreement)

    largest = max(agreement,
                  key=lambda row: abs(float(row['standardized_difference'])))
    assert largest['station_name'] == 'kinross'
    assert largest['statistic'] == 'mean'
    z = float(largest['standardized_difference'])
    p = float(largest['holm_pvalue_all'])
    assert (f'{z:.2f}', f'{p:.3f}') == ('-3.62', '0.981')
    print('Verified 3,347 Edinburgh comparisons and the Kinross result.')


def check_regional():
    tails = rows('regional/areal_tail_contents.csv')
    methods = ('MQ', 'TAYLOR_THIRD', 'VBC')
    for method in methods:
        selected = [row for row in tails if row['method'] == method]
        assert Counter(row['functional'] for row in selected) == {
            'area_average': 23, 'contrast': 8}
        if method != 'MQ':
            assert all(max(float(row['L']), float(row['U'])) <= .05
                       for row in selected)

    averages = [row for row in tails if row['functional'] == 'area_average']
    aquitaine = {row['method']: float(row['U']) for row in averages
                 if row['region_id'] == 'nouvelle_aquitaine'}
    assert (f"{aquitaine['MQ']:.1%}", f"{aquitaine['TAYLOR_THIRD']:.1%}"
            ) == ('44.6%', '2.8%')
    observed = {}
    profiles = rows('regional/headline_profile_ranges.csv')
    for method in methods:
        K = max(float(row['K']) for row in averages if row['method'] == method)
        D = max(float(row['maximum_absolute_D']) for row in profiles
                if row['method'] == method)
        observed[method] = (f'{K:.3f}', f'{D:.3f}')

    assert observed == {'MQ': ('0.633', '1.148'),
                        'TAYLOR_THIRD': ('0.031', '0.141'),
                        'VBC': ('0.036', '0.116')}

    benchmarks = rows('regional/areal_common_law_benchmarks.csv')
    above = Counter(row['country'] for row in benchmarks
                    if row['functional'] == 'area_average'
                    and row['method'] == 'TAYLOR_THIRD'
                    and row['observed_above_range'] == 'True')
    assert above == {'France': 6, 'Canada': 4}
    print('Verified regional CDF discrepancies, tail contents and profiles.')


if __name__ == '__main__':
    check_times()
    check_edinburgh()
    check_regional()
