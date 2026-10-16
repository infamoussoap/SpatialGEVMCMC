"""Use bundled numerical packages and bounded CPU threading."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def configure():
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '2'
    os.environ['MPLCONFIGDIR'] = str(ROOT / '.mplconfig')
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    for path in (ROOT, ROOT / 'vendor'):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
