"""Reproduce the paper's mapped-land posterior comparisons."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DETAIL = HERE / 'regional_area_experiments'
BOUNDARY = DETAIL / 'boundaries'
FULL = HERE / 'regional_full_partitions'
CANADA = FULL / 'refinement'
FOLLOWUP = HERE / 'manuscript_followup'
COUNTRIES = ('UK', 'France', 'Canada')
ADDITIONS = ('canadas_north', 'british_columbia', 'ontario', 'quebec')
STAGES = ('download', 'geometry', 'detailed', 'partitions', 'scalar',
          'sensitivity', 'analysis')


def commands(stage, threads):
    if stage == 'download':
        yield BOUNDARY / 'download_sources.py',
        yield BOUNDARY / 'download_canvec_water.py',
        for layer in ('7', '23'):
            for region in ('atlantic', 'prairies'):
                yield (BOUNDARY / 'download_canvec_water.py', '--layer', layer,
                       '--region', region)

        yield FULL / 'download_missing_boundaries.py',
        yield CANADA / 'raw/fetch_canvec.py',
        yield HERE / 'check_boundary_sources.py',

    elif stage == 'geometry':
        yield BOUNDARY / 'prepare_boundaries.py',
        yield BOUNDARY / 'audit_canada_water.py', '--adopt'
        for country in ('UK', 'France'):
            yield DETAIL / 'region_geometry.py', country
        yield DETAIL / 'prepare_canada_geometry.py',

    elif stage == 'detailed':
        yield DETAIL / 'draw_adapter.py', *COUNTRIES
        yield DETAIL / 'run.py', '--threads', threads

    elif stage == 'partitions':
        yield FULL / 'bind_regions.py', 'bind'
        yield FULL / 'audit_mesh_coverage.py', 'France', 'Canada'
        yield FULL / 'prepare_france_boundaries.py',
        yield FULL / 'prepare_france_geometry.py',
        yield FULL / 'prepare_canada_boundaries.py',
        yield FULL / 'bind_regions.py', 'census'
        refine = CANADA / 'refine_canada_land_nonzero.py'
        yield refine, '--prepare-baselines'
        for region in ADDITIONS:
            yield refine, '--region', region

        yield CANADA / 'merge_refined_canada.py',
        for region in ADDITIONS:
            repair = region in ('quebec', 'canadas_north')
            script = ('prepare_repaired_geometry_certified.py' if repair else
                      'prepare_one_refined_geometry.py')
            yield CANADA / script, '--region', region

        yield CANADA / 'merge_passed_geometry.py',
        for region in ADDITIONS:
            yield CANADA / 'prepare_one_strict_geometry.py', '--region', region
        yield CANADA / 'merge_strict_pieces.py',

    elif stage == 'scalar':
        for country in ('France', 'Canada'):
            yield (FULL / 'validate_scalar_cache.py', country,
                   '--threads', threads)
            yield FULL / 'run_scalar.py', country, '--threads', threads
            folder = FULL if country == 'France' else CANADA / 'strict_merged'
            yield (FULL / 'validate_new_scalar.py', country, '--threads',
                   threads, '--geometry-folder', folder / 'cache' / country)

    elif stage == 'sensitivity':
        primary = FULL / 'outputs/Canada'
        coarse = FULL / 'sensitivity/Canada/coarse'
        yield (FULL / 'run_scalar.py', 'Canada', '--geometry-folder',
               CANADA / 'cache/Canada', '--output', coarse, '--threads',
               threads)
        yield (FULL / 'check_J_sensitivity.py', 'Canada', '--coarse', coarse,
               '--strict', primary)

    elif stage == 'analysis':
        yield DETAIL / 'plot_results.py', *COUNTRIES
        yield DETAIL / 'assess_results.py', *COUNTRIES
        yield DETAIL / 'plot_exceedance_profiles.py', *COUNTRIES
        yield FULL / 'assess_scalar.py',
        yield FOLLOWUP / 'areal_benchmarks/run_benchmarks.py',
        yield FOLLOWUP / 'areal_decomposition/compute.py',
        yield HERE / 'build_area_paper_figures.py',


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('all', *STAGES), nargs='?',
                        default='all')
    parser.add_argument('--threads', type=int, default=min(4, os.cpu_count()
                                                          or 1))
    parser.add_argument('--list', action='store_true',
                        help='Print the commands without executing them.')
    args = parser.parse_args()

    if args.threads < 1:
        parser.error('--threads must be positive')

    stages = STAGES if args.stage == 'all' else (args.stage,)
    environment = dict(os.environ, NUMBA_NUM_THREADS=str(args.threads),
                       MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                       OMP_NUM_THREADS='1')
    for stage in stages:
        for script, *options in commands(stage, str(args.threads)):
            command = [sys.executable, str(script.relative_to(ROOT))]
            command.extend(map(str, options))
            print(shlex.join(command), flush=True)
            if not args.list:
                subprocess.run(command, cwd=ROOT, env=environment, check=True)


if __name__ == '__main__':
    main()
