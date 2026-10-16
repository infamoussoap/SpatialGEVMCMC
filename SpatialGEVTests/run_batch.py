"""Run the 25-by-25 synthetic comparison in separate Python processes."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR))
from bootstrap import CONFIG, OUTPUT


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def write_report(output, config, results, failures, status):
    aggregate = dict(completed=len(results), failed=len(failures),
                      aligned_passes=sum(r['aligned_passed'] for r in results),
                      native_matches=sum(r['native_matches'] for r in results))
    if results:
        aggregate['worst_aligned_errors'] = {
            key: max(r['checks'][key] for r in results)
            for key in results[0]['checks']}
        aggregate['worst_native_differences'] = {
            key: max(r['native_differences'][key] for r in results)
            for key in ('mu_mode_max_abs', 'logsigma_mode_max_abs',
                        'field_mode_max_standardized',
                        'station_sd_max_relative', 'xi_mode_abs')}
    save_json(output / 'summary.json', dict(config=config, status=status,
                                            aggregate=aggregate,
                                            datasets=results,
                                            failures=failures))
    rows = []
    lines = [f"Mesh: {config['size']} x {config['size']} vertices",
             f"Stations: {config['stations']} randomly chosen vertices",
             f"GEV observations per station: {config['blocks']}",
             f"Dataset seeds: {config['seeds']}", f'Status: {status}', '',
             'Seed  Aligned  Native  Max mode error  Covariance error  '
             'Native max SD difference']
    for result in results:
        checks = result['checks']
        native = result['native_differences']
        rows.append(dict(seed=result['seed'],
                         aligned_passed=result['aligned_passed'],
                         native_matches=result['native_matches'],
                         aligned_mode_max_abs=checks['joint_mean_max_abs'],
                         aligned_covariance_relative=checks[
                             'joint_covariance_relative'],
                         native_mu_max_abs=native['mu_mode_max_abs'],
                         native_logsigma_max_abs=native[
                             'logsigma_mode_max_abs'],
                         native_mode_max_standardized=native[
                             'field_mode_max_standardized'],
                         native_sd_max_relative=native[
                             'station_sd_max_relative'],
                         elapsed_s=result['elapsed_s']))
        rows[-1].update(result.get('timings', {}))
        lines.append(
            f"{result['seed']:4}  {str(result['aligned_passed']):7}  "
            f"{str(result['native_matches']):6}  "
            f"{checks['joint_mean_max_abs']:14.6g}  "
            f"{checks['joint_covariance_relative']:16.6g}  "
            f"{native['station_sd_max_relative']:24.3%}")
    lines.extend(['', 'Mode errors include all mesh coefficients and the',
                  'five marginal coordinates. Covariance errors compare the',
                  'joint covariance of 200 station predictors and five',
                  'marginal coordinates. Native results use the unmodified',
                  'SpatialGEV model; aligned results use matching scaling',
                  'and shape priors. No production source was modified.'])
    for result in results:
        if 'timings' in result:
            lines.extend(['', f"Runtime for seed {result['seed']}:"])
            for name, seconds in result['timings'].items():
                lines.append(f'  {name}: {seconds:.3f} seconds')
            lines.append(f"  total_s: {result['elapsed_s']:.3f} seconds")
    for failure in failures:
        lines.extend(['', f"Failed seed {failure['seed']}:",
                      failure['message']])
    (output / 'summary.txt').write_text('\n'.join(lines) + '\n')
    if rows:
        with (output / 'summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def run_batch(args):
    output = args.output_dir.resolve()
    if output.is_relative_to(TEST_DIR.parent / 'reference_results'):
        raise ValueError('Fresh fits cannot overwrite frozen references')
    output.mkdir(parents=True, exist_ok=True)
    config = dict(size=args.size, stations=args.stations, blocks=args.blocks,
                   seeds=args.seeds)
    results, failures = [], []
    write_report(output, config, results, failures, 'running')
    for i, seed in enumerate(args.seeds, 1):
        case = output / f'seed_{seed}'
        case.mkdir(exist_ok=True)
        comparison = case / 'comparison.json'
        existing = json.loads(comparison.read_text()) if (
            args.resume and comparison.exists()) else None
        if existing and all((existing['mesh_size'] == args.size,
                             existing['stations'] == args.stations,
                             existing['blocks'] == args.blocks,
                             existing['aligned_passed'])):
            from verify_results import verify_case
            try:
                verify_case(case)
            except (ValueError, KeyError, OSError) as error:
                print(f'Invalid cached seed {seed}; refitting: {error}',
                      flush=True)
            else:
                print(f'[{i}/{len(args.seeds)}] Reusing verified seed {seed}',
                      flush=True)
                results.append(existing)
                write_report(output, config, results, failures, 'running')
                continue
        comparison.unlink(missing_ok=True)
        print(f'[{i}/{len(args.seeds)}] Starting seed {seed}', flush=True)
        save_json(output / 'progress.json', dict(status='running', seed=seed,
                                                 dataset=i,
                                                 total=len(args.seeds)))
        command = [sys.executable, str(TEST_DIR / 'test_spatialgev.py'),
                   '--size', str(args.size), '--stations', str(args.stations),
                   '--blocks', str(args.blocks), '--seeds', str(seed),
                   '--output-dir', str(output), '--rscript', args.rscript,
                   '--no-summary']
        started = time.perf_counter()
        with (case / 'run.log').open('w') as log:
            process = subprocess.run(command, stdout=log,
                                      stderr=subprocess.STDOUT)
        if comparison.exists():
            result = json.loads(comparison.read_text())
            results.append(result)
        if process.returncode:
            tail = (case / 'run.log').read_text().splitlines()[-8:]
            message = '\n'.join(tail)
            failure = dict(seed=seed, exit_code=process.returncode,
                            message=message)
            failures.append(failure)
            save_json(case / 'failure.json', failure)
            print(f'Seed {seed} failed: {message}', flush=True)
        else:
            (case / 'failure.json').unlink(missing_ok=True)
            print(f'Seed {seed} completed in '
                  f'{time.perf_counter() - started:.1f}s', flush=True)
        write_report(output, config, results, failures, 'running')
    status = 'completed_with_failures' if failures else 'completed'
    write_report(output, config, results, failures, status)
    save_json(output / 'progress.json', dict(status=status,
                                             completed=len(results),
                                             failures=len(failures)))
    return 1 if failures else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=25)
    parser.add_argument('--stations', type=int, default=100)
    parser.add_argument('--blocks', type=int, default=30)
    parser.add_argument('--seeds', nargs='+', type=int,
                        default=CONFIG['seeds'])
    parser.add_argument('--output-dir', type=Path,
                        default=OUTPUT)
    parser.add_argument('--rscript', default='Rscript')
    parser.add_argument('--resume', action='store_true')
    sys.exit(run_batch(parser.parse_args()))
