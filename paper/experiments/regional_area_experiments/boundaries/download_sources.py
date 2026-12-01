"""Fetch the administrative boundaries and GSHHG release for the paper."""
import hashlib
from pathlib import Path
import tempfile

import requests

from prepare_boundaries import RAW, SOURCES


GSHHG = ('https://github.com/GenericMappingTools/gshhg-gmt/releases/download/'
         '2.3.7/gshhg-shp-2.3.7.zip')
HASHES = {
    'gshhg-shp-2.3.7.zip':
        '8dbbe7e071e77e9e75f2d639239099ebca8d5c16d6a07df8169729d49f15cf41',
    'france_sandre_2025.zip':
        '73c5c2358e2ba2bc3bec9a6128ee5426dd7771fcf125b803bbae77324e22fe53',
    'uk_ons_2024_bgc.geojson':
        '87ae4bab76e87aec0f495546f53b5737f2e0cffdc02d05dc5891535bd63f9cbf',
    'canada_statcan_2021_cbf.geojson':
        '63419820482c5e2f89e492aa96ec737202aa009df35d8616e7f0432b279a7ac1',
}


def verify(path, name):
    with path.open('rb') as stream:
        fingerprint = hashlib.file_digest(stream, 'sha256').hexdigest()

    if fingerprint != HASHES[name]:
        raise ValueError(f'{name} differs from the paper source. '
                         f'Expected {HASHES[name]}, received {fingerprint}.')


def fetch(name, url, params=None):
    path = RAW / name

    if path.exists():
        verify(path, name)
        return

    with tempfile.NamedTemporaryFile(dir=RAW, delete=False) as stream:
        temporary = Path(stream.name)

        try:
            with requests.get(url, params=params, stream=True,
                              timeout=(30, 180)) as response:
                response.raise_for_status()

                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)

            stream.flush()
            verify(temporary, name)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    RAW.mkdir(parents=True, exist_ok=True)
    fetch('gshhg-shp-2.3.7.zip', GSHHG)

    for source in SOURCES.values():
        fetch(source['file'], source['url'], source.get('query'))
