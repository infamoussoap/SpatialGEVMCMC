"""Run UK and Canada fits, then the complete analysis and plotting pipeline."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

from paths import laplace_case, mcmc_case


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def cooldown(dataset, seconds, status, events):
    event = dict(dataset=dataset, seconds_required=seconds,
                 started_at=utc_now())
    events.append(event)
    started = time.monotonic()
    status.update(state='cooling', active=dataset, process_pid=None)
    print(f'Cooling for {seconds}s before {dataset} MCMC.', flush=True)
    while True:
        remaining = seconds - (time.monotonic() - started)
        status.update(updated_at=utc_now(), cooldown_remaining_s=max(
            0, remaining))
        save_json(ROOT / 'status.json', status)
        save_json(ROOT / 'cooldown_audit.json', events)
        if remaining <= 0:
            break
        time.sleep(min(10, remaining))
    event.update(finished_at=utc_now(), elapsed_s=time.monotonic() - started)
    save_json(ROOT / 'cooldown_audit.json', events)
    return event


def completed_case(case, settings, dataset, method):
    summary_file = case / 'summary.json'
    if not summary_file.exists():
        return False
    summary = json.loads(summary_file.read_text())
    if not summary.get('complete'):
        return False
    saved = json.loads((case / 'configuration.json').read_text())
    if method == 'MCMC':
        expected = settings.copy()
        expected['model'] = expected.pop('datasets')[dataset]
        expected['seed'] = expected.pop('seeds')[dataset]
        expected['dataset'] = dataset
        matches = saved == expected
    else:
        matches = (saved['model'] == settings['datasets'][dataset]
                   and saved['xi'] == settings['xi']
                   and saved['seed'] == settings['seeds'][dataset] + 1729
                   and saved['draws'] == 25000)
    if not matches:
        raise ValueError(f'{case.name}: saved settings differ; preserve '
                         'the existing results before changing this run')
    return True


def run_process(arguments, log_file, status):
    with Path(log_file).open('a', buffering=1) as log:
        process = subprocess.Popen(
            [sys.executable, '-u', *map(str, arguments)], cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1)
        status.update(process_pid=process.pid, updated_at=utc_now())
        save_json(ROOT / 'status.json', status)
        try:
            for line in process.stdout:
                log.write(line)
                print(line, end='', flush=True)
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            status.update(state='interrupted', process_pid=None)
            save_json(ROOT / 'status.json', status)
            raise
    status.update(process_pid=None, updated_at=utc_now())
    if code:
        status.update(state='failed', return_code=code)
        save_json(ROOT / 'status.json', status)
        raise SystemExit(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--fits-only', action='store_true')
    group.add_argument('--analyze-only', action='store_true')
    parser.add_argument('--skip-prefix', action='store_true')
    parser.add_argument('--start-canada-now', action='store_true')
    args = parser.parse_args()
    settings = json.loads((ROOT / 'settings.json').read_text())
    status = dict(state='starting', completed=[], process_pid=None,
                  manager_pid=os.getpid())
    audit_file = ROOT / 'cooldown_audit.json'
    events = json.loads(audit_file.read_text()) if audit_file.exists() else []
    if not args.analyze_only:
        for method, case_for in (('MCMC', mcmc_case),
                                 ('SpatialGEV', laplace_case)):
            for dataset in ('Canada', 'UK'):
                case = case_for(dataset)
                if completed_case(case, settings, dataset, method):
                    status['completed'].append(case.name)
                    print(f'Reusing completed {case.name}.', flush=True)
                    continue
                if method == 'MCMC' and dataset == 'Canada' and (
                        args.start_canada_now):
                    event = dict(dataset=dataset, skipped=True,
                                 user_requested_immediate_start=True,
                                 elapsed_s=0, started_at=utc_now(),
                                 finished_at=utc_now())
                    events.append(event)
                    save_json(audit_file, events)
                elif method == 'MCMC':
                    event = cooldown(dataset,
                                     settings['cooldown_before_each_fit_s'],
                                     status, events)
                else:
                    event = None
                execution = dict(started_at=utc_now(), cooldown=event,
                                 dataset=dataset, method=method)
                started = time.monotonic()
                status.update(state='fitting', active=case.name)
                run_process([case / 'run.py'], case / 'run.log', status)
                execution.update(finished_at=utc_now(),
                                 fit_and_analysis_wall_s=(
                                     time.monotonic() - started))
                save_json(case / 'execution_timing.json', execution)
                status['completed'].append(case.name)
    if not args.fits_only:
        status.update(state='analyzing', active='analysis and plots')
        arguments = [ROOT / 'analyze_all.py']
        if args.skip_prefix:
            arguments.append('--skip-prefix')
        run_process(arguments, ROOT / 'analysis.log', status)
    status.update(state='complete', active=None, updated_at=utc_now())
    save_json(ROOT / 'status.json', status)


if __name__ == '__main__':
    main()
