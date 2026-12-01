"""Download all available 1996--2025 MIDAS QC-version-1 rainfall files."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import ssl
import sys
import threading
import time
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / 'data/raw_data/UK'
HOST = 'dap.ceda.ac.uk'
BASE = ('/badc/ukmo-midas-open/data/uk-daily-rain-obs/'
        'dataset-version-202607/')
PREFIX = 'midas-open_uk-daily-rain-obs_dv-202607'
YEAR_FILE = re.compile(r'_qcv-1_(\d{4})\.csv$')


def read_token():
    token = os.environ.get('CEDA_TOKEN', '').strip()
    if token:
        return token
    if not sys.stdin.isatty():
        raise ValueError('Set CEDA_TOKEN or run in an interactive terminal')

    import termios

    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    current = termios.tcgetattr(fd)
    current[3] &= ~(termios.ECHO | termios.ICANON)
    current[6][termios.VMIN] = 1
    current[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSAFLUSH, current)
    print('CEDA token: ', end='', flush=True)
    try:
        token = sys.stdin.readline().strip()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)
        print()

    return token


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def station_metadata(payload):
    lines = payload.decode('utf-8-sig').splitlines()
    start, stop = lines.index('data') + 1, lines.index('end data')
    rows = csv.DictReader(io.StringIO('\n'.join(lines[start:stop])))
    selected = []
    for row in rows:
        first, last = int(row['first_year']), int(row['last_year'])
        if first <= 2025 and last >= 1996:
            selected.append(row)

    return selected


class CedaClient:
    """Reuse one authenticated HTTPS connection per download thread."""

    def __init__(self, token):
        self.headers = {'Authorization': 'Bearer ' + token,
                        'Accept-Encoding': 'gzip',
                        'User-Agent': 'lrgev-rainfall-download/1.0'}
        self.local = threading.local()
        self.context = ssl.create_default_context()

    def fetch(self, relative, optional=False):
        for attempt in range(7):
            connection = getattr(self.local, 'connection', None)
            if connection is None:
                connection = http.client.HTTPSConnection(
                    HOST, context=self.context, timeout=90)
                self.local.connection = connection

            try:
                connection.request('GET', BASE + quote(relative, safe='/'),
                                   headers=self.headers)
                response = connection.getresponse()
                payload = response.read()
                if response.status in (401, 403):
                    raise PermissionError('CEDA rejected authentication')
                if response.status == 404 and optional:
                    return None
                if response.status != 200:
                    raise OSError(f'HTTP {response.status}: {relative}')

                length = response.getheader('Content-Length')
                if length is not None and len(payload) != int(length):
                    raise OSError('Incomplete HTTP response: ' + relative)
                if response.getheader('Content-Encoding') == 'gzip':
                    payload = gzip.decompress(payload)

                return payload
            except PermissionError:
                raise
            except (OSError, http.client.HTTPException, EOFError):
                connection.close()
                self.local.connection = None
                if attempt == 6:
                    raise

                time.sleep(min(30, 2**attempt))


def list_station(client, station, cache):
    identifier = station['src_id'].zfill(5)
    stem = identifier + '_' + station['station_file_name']
    county = station['historic_county']
    folder = f'{county}/{stem}'
    cached = cache / (identifier + '.json')
    if cached.exists():
        return json.loads(cached.read_text())

    listing = client.fetch(folder + '/qc-version-1/', optional=True)
    files = []
    if listing is not None:
        for line in listing.decode('utf-8').splitlines():
            link = re.search(r'href="([^"]+)"', line)
            if link is None:
                continue

            name = link.group(1)
            match = YEAR_FILE.search(name)
            if match is None or not 1996 <= int(match.group(1)) <= 2025:
                continue
            if Path(name).name != name:
                raise ValueError('Unexpected path in station listing')

            size = int(line.rsplit(None, 1)[-1])
            files.append(dict(file=folder + '/qc-version-1/' + name,
                bytes=size, year=int(match.group(1)), kind='daily'))

    capability = f'{folder}/{PREFIX}_{county}_{stem}_capability.csv'
    result = dict(src_id=identifier, files=files, capability=capability,
                  qc_version_1_available=listing is not None)
    write_json(cached, result)
    return result


def download_file(client, record):
    path = RAW / record['file']
    payload = path.read_bytes() if path.is_file() else None
    expected = record.get('bytes')
    valid = (payload is not None
             and (expected is None or len(payload) == expected)
             and payload.rstrip().endswith(b'end data'))
    if not valid:
        payload = client.fetch(record['file'],
                               optional=record['kind'] == 'capability')
        if payload is None:
            return dict(record, available=False)
        if expected is not None and len(payload) != expected:
            raise ValueError('File size differs from CEDA: ' + record['file'])
        if not payload.rstrip().endswith(b'end data'):
            raise ValueError('Incomplete BADC-CSV file: ' + record['file'])

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.csv.part')
        temporary.write_bytes(payload)
        temporary.replace(path)

    checksum = (hashlib.sha256(payload).hexdigest()
                if len(payload) <= 10_000_000 else None)
    return dict(record, bytes=len(payload), sha256=checksum, available=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1:
        raise ValueError('Use at least one download worker')

    client = CedaClient(read_token())
    RAW.mkdir(parents=True, exist_ok=True)
    cache = RAW / '.download_state/listings'
    cache.mkdir(parents=True, exist_ok=True)
    metadata_name = PREFIX + '_station-metadata.csv'
    metadata = None
    for name in [metadata_name, '00README_catalogue_and_licence.txt',
                 PREFIX + '_change_log.txt']:
        payload = client.fetch(name)
        (RAW / name).write_bytes(payload)
        if name == metadata_name:
            metadata = payload

    stations = station_metadata(metadata)
    report = dict(phase='cataloguing', stations=len(stations),
                  stations_checked=0, completed_files=0, completed_bytes=0)
    status_path = RAW / '.download_state/status.json'
    records, listings = [], []
    started = last_report = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(list_station, client, station, cache)
                   for station in stations]
        for future in as_completed(futures):
            listing = future.result()
            listings.append(listing)
            records.extend(listing['files'])
            records.append(dict(file=listing['capability'], kind='capability'))
            report['stations_checked'] += 1
            if time.monotonic() - last_report >= 20:
                write_json(status_path, report)
                print(json.dumps(report), flush=True)
                last_report = time.monotonic()

    expected_daily = sum(row['kind'] == 'daily' for row in records)
    report.update(phase='downloading', expected_files=len(records),
                  expected_daily_files=expected_daily)
    write_json(status_path, report)
    print(json.dumps(report), flush=True)
    completed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(download_file, client, record)
                   for record in records]
        for future in as_completed(futures):
            record = future.result()
            completed.append(record)
            report['completed_files'] += 1
            if record['available']:
                report['completed_bytes'] += record['bytes']
            if time.monotonic() - last_report >= 20:
                report['elapsed_seconds'] = round(time.monotonic() - started)
                write_json(status_path, report)
                print(json.dumps(report), flush=True)
                last_report = time.monotonic()

    daily = [row for row in completed if row['kind'] == 'daily']
    if not all(row['available'] for row in daily):
        raise ValueError('One or more required daily files are missing')
    counts = {str(year): sum(row['year'] == year for row in daily)
              for year in range(1996, 2026)}
    manifest = dict(complete=True, dataset_version='202607', qc_version=1,
        years=[1996, 2025], source='https://' + HOST + BASE,
        stations_checked=len(listings), daily_files=len(daily),
        daily_files_by_year=counts, files=sorted(completed,
            key=lambda row: row['file']),
        missing_qc_version_1=[row['src_id'] for row in listings
                             if not row['qc_version_1_available']])
    write_json(RAW / 'download_manifest.json', manifest)
    report.update(phase='complete', daily_files_by_year=counts,
                  elapsed_seconds=round(time.monotonic() - started))
    write_json(status_path, report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
