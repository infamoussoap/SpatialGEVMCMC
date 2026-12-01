"""Integrate only new regional B columns and merge exact inherited results."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

import numba as nb
import numpy as np

from scalar_moments import (HERE, REGIONAL, DrawAdapter, file_hash,
                            integrate_saved, prepare_cache, read_json,
                            write_json)
from draw_adapter import coefficient

METHODS = ['MCMC', 'MQ', 'TAYLOR_THIRD', 'VBC']
REGION_COUNTS = dict(France=13, Canada=6)


def load_inputs(country, geometry_folder):
    coverage = read_json(HERE / 'coverage_audit'
                          / (country + '_official_coverage.json'))
    assert coverage['all_footprints_fully_mesh_covered']
    if country == 'Canada':
        assert coverage['complete_country_administrative_membership']
    else:
        assert coverage['region_count'] == 13
    reuse = read_json(HERE / 'reuse_map.json')
    order = reuse['full_region_order'][country]
    new_order = reuse['new_region_order'][country]
    assert len(order) == REGION_COUNTS[country]
    new_regions = read_json(geometry_folder / 'regions.json')
    assert [row['region_id'] for row in new_regions] == new_order
    report = read_json(geometry_folder / 'geometry_report.json')
    geometry_path = geometry_folder / 'integration_geometry.npz'
    assert report['passed']
    assert file_hash(geometry_path) == report['arrays_sha256']
    old_regions = read_json(REGIONAL / 'cache' / country / 'regions.json')
    metadata = {row['region_id']: row for row in new_regions}
    inherited = reuse['inherited'][country]
    for row in inherited:
        assert order[row['full_index']] == row['region_id']
        old = old_regions[row['old_region_index']]
        assert old['region_id'] == row['region_id']
        for key in ['old_boundary', 'old_geometry_report']:
            assert file_hash(Path(row[key + '_path'])) == row[key + '_sha256']
        old_geometry = (REGIONAL / 'cache' / country
                        / 'integration_geometry.npz')
        assert file_hash(old_geometry) == row['geometry_arrays_sha256']
        for method in METHODS:
            source = Path(row['area_average_paths'][method])
            assert file_hash(source) == row['area_average_sha256'][method]
        metadata[row['region_id']] = dict(old, exact_saved_column_reused=True)
    assert set(metadata) == set(order)
    return ([metadata[key] for key in order], new_regions, inherited,
            geometry_path, coverage)


def run_country(country, geometry_folder, output, batch_size):
    regions, new_regions, inherited, geometry_path, coverage = load_inputs(
        country, geometry_folder)
    adapter = DrawAdapter(country)
    adapter.ensure_gaussian_cache(progress=False)
    path = geometry_folder / 'scalar_moments.npz'
    if not path.with_suffix('.json').exists():
        prepare_cache(country, geometry_path, path)
    metadata = read_json(path.with_suffix('.json'))
    assert metadata['geometry_sha256'] == file_hash(geometry_path)
    assert metadata['arrays_sha256'] == file_hash(path)
    assert metadata['adapter_source_signature'] == (
        adapter.source_manifest()['signature'])
    validation = read_json(HERE / 'cache' / country
                            / 'validation_against_saved_B.json')
    assert validation['passed']
    assert validation['source_sha256'] == file_hash(HERE / 'scalar_moments.py')
    cache = dict(np.load(path))
    config = dict(country=country, model_fingerprint=adapter.model_fingerprint,
        adapter_source_signature=adapter.source_manifest()['signature'],
        moments_sha256=file_hash(path),
        geometry_sha256=file_hash(geometry_path),
        source_sha256=file_hash(HERE / 'scalar_moments.py'),
        full_region_order=[row['region_id'] for row in regions],
        new_region_order=[row['region_id'] for row in new_regions],
        inherited=inherited, batch_size=batch_size,
        MCMC_chains=adapter.chains,
        retained_per_chain=adapter.retained_per_chain,
        approximation_draws=adapter.approximation_draws,
        relative_Taylor_tail_tolerance=1e-13,
        no_new_MCMC=True, no_exceedance_grid=True)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / 'configuration.json'
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError('Scalar configuration differs: ' + country)
    write_json(config_path, config)
    write_json(output / 'regions.json', regions)
    if (output / 'complete.json').exists():
        assert read_json(output / 'complete.json')['complete']
        print(country, 'scalar results already complete', flush=True)
        return
    status_path = output / 'status.json'
    status = read_json(status_path) if status_path.exists() else dict(
        complete=False, next_draw={method: 0 for method in METHODS},
        elapsed_s={method: 0. for method in METHODS})
    counts = {method: adapter.mcmc_draws if method == 'MCMC' else 20000
              for method in METHODS}
    arrays, errors = {}, {}
    for method, count in counts.items():
        folder = output / method
        folder.mkdir(exist_ok=True)
        for name, container in [('area_average', arrays),
                                 ('integration_error_bound', errors)]:
            filename = folder / (name + '.npy')
            if filename.exists():
                array = np.load(filename, mmap_mode='r+')
                assert array.shape == (count, len(regions))
            else:
                array = np.lib.format.open_memmap(filename, mode='w+',
                    dtype=float, shape=(count, len(regions)))
            container[method] = array
    indices = [config['full_region_order'].index(row['region_id'])
               for row in new_regions]
    sources = {(method, row['full_index']): np.load(
        row['area_average_paths'][method], mmap_mode='r')[:,
        row['old_region_index']] for row in inherited for method in METHODS}

    def commit(method, first, stop, mu, eta, xi):
        if stop <= status['next_draw'][method]:
            return
        if first != status['next_draw'][method]:
            raise ValueError('Scalar retained-prefix gap')
        started = time.perf_counter()
        values, bound = integrate_saved(mu, eta, coefficient(xi), cache)
        assert np.isfinite(values).all() and np.isfinite(bound).all()
        arrays[method][first:stop, indices] = values
        errors[method][first:stop, indices] = bound
        for row in inherited:
            column = row['full_index']
            arrays[method][first:stop, column] = sources[
                method, column][first:stop]
            errors[method][first:stop, column] = 0.
        arrays[method].flush()
        errors[method].flush()
        status['next_draw'][method] = stop
        status['elapsed_s'][method] += time.perf_counter() - started
        status['updated_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(status_path, status)

    for first, stop, mu, eta, xi in adapter.iter_mcmc(batch_size):
        commit('MCMC', first, stop, mu, eta, xi)
    for first, stop, fields, xi in adapter.iter_approximations(batch_size):
        for method, (mu, eta) in fields.items():
            commit(method, first, stop, mu, eta, xi)
    assert status['next_draw'] == counts
    for method in METHODS:
        assert np.isfinite(arrays[method]).all()
        for row in inherited:
            column = row['full_index']
            np.testing.assert_array_equal(arrays[method][:, column],
                                            sources[method, column])
    status.update(complete=True, country=country,
        completed_utc=datetime.now(timezone.utc).isoformat(),
        maximum_error_bound={method: float(value.max())
                             for method, value in errors.items()},
        exact_inherited_columns=[row['region_id'] for row in inherited],
        error_bound_scope='Taylor/simplex-basis compression error only; '
            'inherited columns have zero added compression error. Geometry '
            'and Jacobian approximations and floating summation comparison '
            'budgets are assessed separately.',
        area_average_sha256={method: file_hash(output / method
            / 'area_average.npy') for method in METHODS},
        model_fingerprint=adapter.model_fingerprint,
        full_coverage_gate_passed=True, no_new_sampling=True)
    write_json(status_path, status)
    write_json(output / 'complete.json', status)
    print(country, json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('country', choices=['France', 'Canada'])
    parser.add_argument('--geometry-folder', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=10)
    parser.add_argument('--provisional-baseline', action='store_true')
    args = parser.parse_args()
    nb.set_num_threads(args.threads)
    default = HERE / ('refinement/strict_merged/cache'
                      if args.country == 'Canada' else 'cache') / args.country
    geometry = args.geometry_folder or default
    output = args.output or HERE / 'outputs' / args.country
    if args.country == 'Canada' and not args.provisional_baseline:
        regions = read_json(geometry / 'regions.json')
        if not all('CanVec' in row.get('source_properties', row).get(
                'mask_refinement', '') for row in regions):
            raise ValueError('Final Canadian B requires corrected land; '
                             'use --provisional-baseline only for sensitivity')
        report = read_json(geometry / 'geometry_report.json')
        if (output.resolve() == (HERE / 'outputs/Canada').resolve()
                and report['maximum_jacobian_relative_residual'] > 1e-5):
            raise ValueError('Final Canadian B requires the strict J cache; '
                             'store the coarse law in a sensitivity folder')
    if args.provisional_baseline:
        final_output = HERE / 'outputs' / args.country
        if (args.output is None
                or args.output.resolve() == final_output.resolve()):
            raise ValueError('Provisional output needs a separate folder')
        print('Provisional baseline only; not final land-area results',
              flush=True)
    with (HERE / ('scalar_' + args.country + '.lock')).open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_country(args.country, geometry, output, args.batch_size)


if __name__ == '__main__':
    main()
