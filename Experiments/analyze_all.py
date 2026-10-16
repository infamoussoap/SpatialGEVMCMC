"""Analyze current posterior draws and generate all comparison plots."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

from paths import laplace_case, mcmc_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-prefix', action='store_true')
    args = parser.parse_args()
    for dataset in ('UK', 'Canada'):
        for folder in (mcmc_case(dataset), laplace_case(dataset)):
            summary = folder / 'summary.json'
            if not summary.exists() or not json.loads(
                    summary.read_text()).get('complete'):
                raise FileNotFoundError(f'Complete the fit in {folder.name}')
    comparison = Path('mcmc_vs_laplace')
    followups = comparison / 'followups'
    stages = [('aggregate.py', [])]
    if not args.skip_prefix:
        stages.append(('prefix_convergence/analyze.py', []))
    stages += [(comparison / name, []) for name in
               ('compare.py', 'plots.py', 'details.py', 'figures.py')]
    stages += [(followups / 'analyze.py', ['all']),
               (followups / 'uncertainty.py', []),
               (followups / 'plots.py', []),
               (followups / 'station_funnels/plot_funnels.py', [])]
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    history = []
    for relative, arguments in stages:
        relative = Path(relative)
        label = str(relative).replace('/', '__')
        print(f'Analysis stage: {relative}', flush=True)
        with (logs / f'{label}.log').open('w', buffering=1) as log:
            process = subprocess.Popen(
                [sys.executable, '-u', str(ROOT / relative), *arguments],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1)
            try:
                for line in process.stdout:
                    log.write(line)
                    print(line, end='', flush=True)
                code = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        history.append(dict(script=str(relative), arguments=arguments,
                            return_code=code))
        (ROOT / 'analysis_stages.json').write_text(
            json.dumps(history, indent=2) + '\n')
        if code:
            raise SystemExit(code)
    print('All numerical analyses and plots completed.', flush=True)


if __name__ == '__main__':
    main()
