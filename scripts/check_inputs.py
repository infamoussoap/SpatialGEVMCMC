"""Check all six experiment inputs without optimization or sampling."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    scripts = [
        'Experiments/UK_MCMC/run.py',
        'Experiments/Canada_MCMC/run.py',
        'Experiments/UK_SpatialGEV/run.py',
        'Experiments/Canada_SpatialGEV/run.py',
        'higher_resolution_canada_mesh/mcmc/run.py',
        'higher_resolution_canada_mesh/Canada_SpatialGEV/run.py']
    environment = os.environ.copy()
    environment['PYTHONDONTWRITEBYTECODE'] = '1'
    for script in scripts:
        print(f'Checking {script}', flush=True)
        subprocess.run([sys.executable, str(ROOT / script), '--check-inputs'],
                       cwd=ROOT, env=environment, check=True)
    print('All six input checks passed; no fits or sampling performed.')


if __name__ == '__main__':
    main()
