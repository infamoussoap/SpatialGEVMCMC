"""Reproduce the three national fits and their station-level comparisons."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
COUNTRIES = ['UK', 'France', 'Canada']


def run_script(script, *arguments):
    command = [sys.executable, '-u', str(ROOT / script), *arguments]
    print('Running', ' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def check_offsets(country):
    folder = ROOT / 'package/_shared/configurations'
    path = ROOT / 'data/provenance/pooled_gev' / f'{country}.json'
    offsets = json.loads(path.read_text())['candidate_offsets']

    for method in ['mcmc', 'l_mq']:
        settings_path = folder / f'{country}_{method}.json'
        model = json.loads(settings_path.read_text())['model']
        if any(model[key] != value for key, value in offsets.items()):
            raise ValueError(f'{country} {method} differs from the pooled fit')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--countries', nargs='+', choices=COUNTRIES,
                        default=COUNTRIES)
    args = parser.parse_args()

    run_script('data/scripts/fit_pooled_offsets.py', '--datasets',
               *args.countries)
    for country in args.countries:
        check_offsets(country)
        run_script('results/scripts/run_national.py', country)

    if set(args.countries) == set(COUNTRIES):
        for name in ['verify_sources', 'compare_cdfs',
                     'plot_france_sensitivity', 'summarize_runtime']:
            run_script(f'vbc_comparison/scripts/{name}.py')


if __name__ == '__main__':
    main()
