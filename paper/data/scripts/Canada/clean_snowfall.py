"""Rebuild Canadian maxima with shared selection."""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'data/scripts'))

from prepare_annual_maxima import main


if __name__ == '__main__':
    sys.argv[1:1] = ['--datasets', 'Canada']
    main()
