"""Download official metropolitan Météo-France daily archives."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / 'data/raw_data/France'
CATALOGUE_URL = ('https://www.data.gouv.fr/api/1/datasets/'
                 'donnees-climatologiques-de-base-quotidiennes/')


def download(row):
    path = RAW / 'archives' / row['name']
    status = 'cached'

    if not path.exists():
        temporary = path.with_suffix('.partial')
        status = 'downloaded'

        for attempt in range(5):
            try:
                request = Request(row['url'], headers={
                    'User-Agent': 'France-temperature-GEV-research/1.0'})
                with urlopen(request, timeout=180) as response:
                    with temporary.open('wb') as stream:
                        while block := response.read(1024 * 1024):
                            stream.write(block)

                with gzip.open(temporary, 'rt') as stream:
                    if not stream.readline().startswith('NUM_POSTE;'):
                        raise ValueError('Unexpected archive header')

                temporary.replace(path)
                break
            except Exception:
                temporary.unlink(missing_ok=True)
                if attempt == 4:
                    raise

                time.sleep(2 ** attempt)

    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)

    return dict(**row, status=status, bytes=path.stat().st_size,
                sha256=digest.hexdigest(),
                local_path=str(path.relative_to(ROOT)))


def main():
    started = time.perf_counter()
    (RAW / 'archives').mkdir(parents=True, exist_ok=True)
    catalogue = RAW / 'dataset_catalogue.json'

    if not catalogue.exists():
        catalogue.write_bytes(urlopen(CATALOGUE_URL, timeout=60).read())

    data = json.loads(catalogue.read_text())
    rows = []
    pattern = (r'QUOT_departement_(\d{2})_periode_'
               r'(\d{4})-(\d{4})_RR-T-Vent$')
    required = set(range(1996, 2026))
    coverage = {f'{i:02d}': set() for i in range(1, 96)}

    for resource in data['resources']:
        match = re.fullmatch(pattern, resource['title'])
        if not match or match[1] not in coverage:
            continue

        years = required.intersection(range(int(match[2]), int(match[3]) + 1))
        if not years:
            continue
        if coverage[match[1]] & years:
            raise ValueError('Overlapping daily archives: ' + match[1])

        coverage[match[1]].update(years)
        period = match[2] + '-' + match[3]
        rows.append(dict(department=match[1], period=period,
            resource_id=resource['id'], url=resource['url'],
            name=resource['url'].rsplit('/', 1)[-1],
            catalogue_bytes=resource.get('filesize'),
            resource_modified=resource.get('last_modified')))

    if any(years != required for years in coverage.values()):
        raise ValueError('Missing French department-year daily archives')
    expected = sum(row['catalogue_bytes'] or 0 for row in rows)
    print(f'{len(rows)} archives; {expected / 1e6:.1f} MB', flush=True)
    records, errors = [], []

    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {pool.submit(download, row): row for row in rows}

        for job in as_completed(jobs):
            try:
                records.append(job.result())
            except Exception as error:
                errors.append(dict(name=jobs[job]['name'], error=str(error)))

            count = len(records) + len(errors)
            if count % 10 == 0 or count == len(rows):
                print(f'{count}/{len(rows)}; {len(errors)} errors',
                      flush=True)

    result = dict(source=CATALOGUE_URL, scope='Metropolitan France + Corsica',
        departments='01 through 95; 20 contains both Corsican departments',
        variable='TX', window=['1996-01-01', '2025-12-31'],
        retrieved_utc=datetime.now(timezone.utc).isoformat(),
        archives=sorted(records, key=lambda row: row['name']),
        errors=errors, complete=not errors,
        downloaded_bytes=sum(row['bytes'] for row in records),
        elapsed_s=time.perf_counter() - started,
        catalogue_sha256=hashlib.sha256(catalogue.read_bytes()).hexdigest())
    (RAW / 'download_manifest.json').write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('complete', 'downloaded_bytes',
                                           'elapsed_s', 'errors')}))

    if errors:
        raise RuntimeError('Incomplete archive download')


if __name__ == '__main__':
    main()
