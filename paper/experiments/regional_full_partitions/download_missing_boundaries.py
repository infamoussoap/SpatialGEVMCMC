"""Cache missing official province and territory footprints individually."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import requests


HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw'
URL = ('https://geo.statcan.gc.ca/geo_wa/rest/services/2021/'
       'Cartographic_boundary_files/MapServer/0/query')
CODES = ['24', '35', '59', '60', '61', '62']


def fetch_province(code):
    path = RAW / f'canada_2021_pr{code}_cbf.geojson'
    metadata_path = RAW / f'canada_2021_pr{code}_download.json'
    offset = 50 if code == '62' else 20
    params = dict(where=f"PRUID = '{code}'", outFields='*', outSR=3347,
                  maxAllowableOffset=offset, geometryPrecision=3, f='geojson')
    if path.exists():
        data = json.loads(path.read_text())
        record = json.loads(metadata_path.read_text())
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if record['sha256'] != actual or record['params'] != params:
            raise ValueError('Cached province geometry provenance differs')
    else:
        response = requests.get(URL, params=params, timeout=120)
        response.raise_for_status()
        data = response.json()
        url = response.url
    if ('features' not in data or len(data['features']) != 1
            or data['features'][0]['properties']['PRUID'] != code):
        raise ValueError(f'Incomplete province {code}: {str(data)[:300]}')
    if not path.exists():
        path.write_bytes(response.content)
        record = dict(code=code, file=path.name, url=url, params=params,
            bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            retrieved_utc=datetime.now(timezone.utc).isoformat())
        metadata_path.write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)
    return data['features'][0], record


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(fetch_province, CODES))


if __name__ == '__main__':
    main()
