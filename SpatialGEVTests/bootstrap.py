"""Resolve validation inputs and numerical packages inside this bundle."""
import hashlib
import json
import os
from pathlib import Path
import sys

TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parent
REFERENCE = ROOT / 'reference_results/SpatialGEVTests/25x25'
OUTPUT = TEST_DIR / 'results'
CONFIG = json.loads((TEST_DIR / 'config.json').read_text())


def configure():
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '2'
    os.environ['JAX_ENABLE_X64'] = 'true'
    os.environ['JAX_PLATFORMS'] = 'cpu'
    sys.dont_write_bytecode = True
    vendor = ROOT / 'Experiments/vendor'
    for path in (TEST_DIR, vendor):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def numerical_sources():
    import JAXSpatialGEV
    import lrsol_asis_gev

    records = {}
    for module in (JAXSpatialGEV, lrsol_asis_gev):
        directory = Path(module.__file__).resolve().parent
        if not directory.is_relative_to(ROOT / 'Experiments/vendor'):
            raise RuntimeError('Numerical package outside bundle: '
                               f'{directory}')
        for path in sorted(directory.glob('*.py')):
            records[str(path.relative_to(ROOT))] = file_hash(path)
    return records
