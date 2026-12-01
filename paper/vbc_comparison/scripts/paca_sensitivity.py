"""Compare French VBC continuation widths on the physical PACA area average."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.stats import ks_2samp, poisson

ROOT = Path(__file__).resolve().parents[2]
SCALAR = ROOT / 'experiments/regional_full_partitions'
sys.path.insert(0, str(SCALAR))

from scalar_moments import (REGIONAL, file_hash, integrate_saved,
                            prepare_cache, read_json, write_json)
from draw_adapter import coefficient


def integrated_draws(mu, eta, xi, shift, cache, column, batch_size):
    n_vertices = mu.shape[1]
    d_mu, d_eta = np.split(shift, [n_vertices])
    region_groups = cache['region_index'] == column
    nodes = cache['vertex_ids'][region_groups]
    degrees = cache['degrees'][region_groups]
    maximum_ranges = np.zeros(len(nodes))
    samples = np.empty(len(mu))

    for first in range(0, len(mu), batch_size):
        part = slice(first, first + batch_size)
        shifted_eta = eta[part] + d_eta
        ranges = np.ptp(shifted_eta[:, nodes], axis=2)
        maximum_ranges = np.maximum(maximum_ranges, ranges.max(axis=0))

        means, _ = integrate_saved(mu[part] + d_mu, shifted_eta,
                                   coefficient(xi[part]), cache)
        samples[part] = means[:, column]

    if poisson.sf(degrees, maximum_ranges).max() > 1e-13:
        raise ValueError('Width-specific draws exceed the integration bound')
    if not np.isfinite(samples).all():
        raise ValueError('Nonfinite area averages')

    return samples


def evaluate(root, regional, scalar, batch_size):
    national = root / 'results/France'
    vbc = root / 'vbc_comparison/France'
    outputs = regional / 'outputs/France'
    geometry = regional / 'cache/France/integration_geometry.npz'
    gaussian = regional / 'cache/France/gaussian_mesh'
    moments = scalar / 'cache/France/validation_moments.npz'

    if not read_json(outputs / 'complete.json')['complete']:
        raise ValueError('Complete the detailed French regional analysis')
    area_config = read_json(outputs / 'configuration.json')
    fit_config = read_json(vbc / 'configuration.json')
    target = area_config['model_fingerprint']
    replay = read_json(gaussian / 'validation.json')
    if (fit_config['model_fingerprint'] != target
            or replay['model_fingerprint'] != target):
        raise ValueError('VBC fits and regional targets differ')

    if not moments.with_suffix('.json').exists():
        prepare_cache('France', geometry, moments)
    metadata = read_json(moments.with_suffix('.json'))
    signature = area_config['adapter_source_signature']
    if (metadata['model_fingerprint'] != target
            or metadata['geometry_sha256'] != file_hash(geometry)
            or metadata['geometry_sha256'] != area_config['geometry_sha256']
            or metadata['adapter_source_signature'] != signature
            or metadata['arrays_sha256'] != file_hash(moments)):
        raise ValueError('Moment cache and regional geometry differ')

    with np.load(moments) as saved:
        cache = dict(saved)
    mu = np.load(gaussian / 'mu.npy', mmap_mode='r')
    eta = np.load(gaussian / 'eta.npy', mmap_mode='r')
    xi = np.load(national / 'l_mq/shared_mq/xi.npy')
    if mu.shape != eta.shape or len(mu) != len(xi) or len(mu) != 20000:
        raise ValueError('Expected all 20,000 paired Gaussian mesh draws')

    regions = read_json(outputs / 'regions.json')
    ids = [region['region_id'] for region in regions]
    column = ids.index('provence_alpes_cote_d_azur')
    reference = np.load(outputs / 'MCMC/area_average.npy')[:, column]
    mcmc_draws = (area_config['mcmc_chains']
                  * area_config['mcmc_retained_per_chain'])
    if len(reference) != mcmc_draws or not np.isfinite(reference).all():
        raise ValueError('Incomplete MCMC area-average reference')

    checks = [(.01, vbc / 'continuation/half_width'), (.02, vbc),
              (.04, vbc / 'continuation/double_width')]
    results = []
    for width, folder in checks:
        report = read_json(folder / 'report.json')
        if (not report['converged'] or report['continuation_width'] != width
                or report['quadrature_order'] != 33
                or report['penalty'] != 1
                or report['exponential_limit'] != 20):
            raise ValueError(f'Incorrect VBC fit for width {width}')

        with np.load(folder / 'fit.npz') as fit:
            shift = fit['field_shift']
        if shift.shape != (2 * mu.shape[1],):
            raise ValueError('Incorrect nodal shift shape')
        samples = integrated_draws(mu, eta, xi, shift, cache, column,
                                   batch_size)
        if width == .02:
            default = np.load(outputs / 'VBC/area_average.npy')[:, column]
            np.testing.assert_allclose(samples, default, atol=1e-8, rtol=0)

        discrepancy = float(ks_2samp(reference, samples).statistic)
        results.append(dict(width=width, K=discrepancy,
                            field_shift_sha256=file_hash(folder / 'fit.npz')))

    return dict(region=regions[column]['region'], MCMC_draws=mcmc_draws,
                Gaussian_draws=len(mu), results=results,
                model_fingerprint=target, adapter_source_signature=signature,
                geometry_sha256=metadata['geometry_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error('Use a positive batch size')

    result = evaluate(ROOT, REGIONAL, SCALAR, args.batch_size)
    output = ROOT / 'vbc_comparison/France/paca_sensitivity.json'
    write_json(output, result)
    for row in result['results']:
        print(f"width={row['width']:.2f}  K={row['K']:.5f}")


if __name__ == '__main__':
    main()
