"""Fit the experiment SpatialGEV approximation on the finer Canada mesh."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import traceback

CASE = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE / 'source_snapshot'))
from bootstrap import configure
configure()

from spatialgev import run_case


def write_status(phase, **values):
    status = dict(phase=phase, pid=os.getpid(),
                  updated_utc=datetime.now(timezone.utc).isoformat(), **values)
    temporary = CASE / 'status.json.tmp'
    temporary.write_text(json.dumps(status, indent=2) + '\n')
    temporary.replace(CASE / 'status.json')


def main():
    if '--check-inputs' in sys.argv[1:]:
        run_case('Canada', CASE, draws=25000)
        return

    lock = (CASE / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write_status('fitting', method='JAXSpatialGEV Laplace MQ', draws=25000)
    run_case('Canada', CASE, draws=25000)
    summary = json.loads((CASE / 'summary.json').read_text())
    if not summary['complete']:
        raise RuntimeError('SpatialGEV fit did not complete')
    write_status('complete', summary_file='summary.json')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_status('failed', error=str(error),
                      traceback=traceback.format_exc())
        raise
