"""Compare complete scalar laws under coarse and strict native-J measures."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from scalar_moments import HERE, file_hash, read_json, write_json

METHODS = ['MCMC', 'MQ', 'TAYLOR_THIRD', 'VBC']


def compare(country, coarse, strict):
    for folder in [coarse, strict]:
        assert read_json(folder / 'complete.json')['complete']
    regions = read_json(coarse / 'regions.json')
    assert [row['region_id'] for row in regions] == [row['region_id']
        for row in read_json(strict / 'regions.json')]
    arrays = [{method: np.load(folder / method / 'area_average.npy',
                               mmap_mode='r') for method in METHODS}
              for folder in [coarse, strict]]
    rows = []
    for j, region in enumerate(regions):
        for method in METHODS:
            before, after = [item[method][:, j] for item in arrays]
            assert before.shape == after.shape
            q0, q1 = [np.quantile(values, [.025, .5, .975],
                method='inverted_cdf') for values in [before, after]]
            K0 = K1 = 0.
            if method != 'MCMC':
                K0, K1 = [float(ks_2samp(item[method][:, j],
                    item['MCMC'][:, j], method='asymp').statistic)
                    for item in arrays]
            rows.append(dict(region=region['region'], method=method,
                maximum_absolute_draw_difference=float(
                    np.max(np.abs(before - after))),
                maximum_absolute_quantile_difference=float(
                    np.max(np.abs(q0 - q1))),
                rounded_two_decimal_quantiles_identical=bool(
                    np.array_equal(q0.round(2), q1.round(2))),
                coarse_K=K0, strict_K=K1, absolute_K_difference=abs(K0 - K1)))
    maximum_q = max(row['maximum_absolute_quantile_difference']
                    for row in rows)
    maximum_K = max(row['absolute_K_difference'] for row in rows)
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        country=country, comparisons=rows,
        maximum_quantile_difference=maximum_q, maximum_K_difference=maximum_K,
        response_unit_precision_gate=.01, CDF_KS_gate=.001,
        passed=bool(maximum_q < .01 and maximum_K < .001),
        all_retained_draws_used=True, population_moments_assumed=False,
        input_hashes={str(folder / method / 'area_average.npy'): file_hash(
            folder / method / 'area_average.npy')
            for folder in [coarse, strict]
            for method in METHODS}, no_new_sampling=True,
        source_sha256=file_hash(Path(__file__)))
    write_json(HERE / 'sensitivity' / country / 'strict_J_sensitivity.json',
                report)
    print(report, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('country', choices=['France', 'Canada'])
    parser.add_argument('--coarse', type=Path, required=True)
    parser.add_argument('--strict', type=Path, required=True)
    args = parser.parse_args()
    compare(args.country, args.coarse, args.strict)
