"""Run SpatialGEV and timestamp its combined stdout/stderr log."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from zoneinfo import ZoneInfo

CASE = Path(__file__).resolve().parent
LOCAL_ZONE = ZoneInfo('Europe/London')


def timestamp():
    return datetime.now(LOCAL_ZONE).isoformat(timespec='seconds')


def write_log(stream, message):
    for line in message.splitlines() or ['']:
        stream.write(f'[{timestamp()}] {line}\n')
    stream.flush()


def write_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    script = CASE / 'run.py'
    command = [sys.executable, '-u', str(script)]
    caffeinate = shutil.which('caffeinate')
    if caffeinate:
        command = [caffeinate, '-i', *command]
    environment = os.environ.copy()
    environment['PYTHONUNBUFFERED'] = '1'
    environment['XDG_CACHE_HOME'] = str(CASE / '.cache')
    with (CASE / 'run.log').open('a', buffering=1) as log:
        try:
            process = subprocess.Popen(
                command, cwd=CASE, env=environment, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', bufsize=1)
            launch = dict(pid=process.pid, logger_pid=os.getpid(),
                          command=command, cwd=str(CASE),
                          started_local=timestamp(),
                          runner_sha256=hashlib.sha256(
                              script.read_bytes()).hexdigest(),
                          launcher_sha256=hashlib.sha256(
                              Path(__file__).read_bytes()).hexdigest(),
                          log=str(CASE / 'run.log'),
                          log_timezone='Europe/London')
            write_json(CASE / 'launch.json', launch)
            write_log(log, f'Started SpatialGEV runner PID {process.pid}; '
                      f'logging process PID {os.getpid()}.')
            for line in process.stdout:
                write_log(log, line.rstrip('\r\n'))
            return_code = process.wait()
            launch.update(finished_local=timestamp(), return_code=return_code)
            write_json(CASE / 'launch.json', launch)
            write_log(log, f'SpatialGEV runner exited with status '
                      f'{return_code}.')
            if return_code:
                raise SystemExit(return_code)
        except Exception:
            write_log(log, traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
