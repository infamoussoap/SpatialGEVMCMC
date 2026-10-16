"""Run the UK MCMC fit and diagnostics."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bootstrap import configure
configure()

from run_mcmc import run_case

if __name__ == '__main__':
    run_case('UK', Path(__file__).resolve().parent)
