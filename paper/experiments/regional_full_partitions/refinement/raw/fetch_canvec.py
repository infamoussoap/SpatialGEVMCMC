"""Fetch and verify complete official CanVec water windows in the four additional Canadian regions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

from pyproj import Transformer
import requests


HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / 'regional_area_experiments/boundaries/raw'
BASE = ('https://egisp.dfo-mpo.gc.ca/arcgis/rest/services/Basemaps/'
        'Canvec_En/MapServer/')
WINDOWS = dict(british_columbia=(-140, 47, -113, 61),
               ontario=(-96, 41, -73, 57), quebec=(-80, 44, -56, 63),
               canadas_north=(-142, 59, -59, 84))
LAYERS = [7, 23, 35]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def fetch_json(url, params, path):
    request_path = path.with_suffix('.request.json')
    if path.exists() and request_path.exists():
        record = json.loads(request_path.read_text())
        assert record['url'] == url and record['params'] == params
        assert record['sha256'] == file_hash(path)
        return json.loads(path.read_text()), record

    for attempt in range(6):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            value = response.json()
            if 'error' in value:
                raise ValueError(value['error'])
            break
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 30))

    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_bytes(response.content)
    temporary.replace(path)
    record = dict(url=url, params=params, exact_response_url=response.url,
        downloaded_utc=datetime.now(timezone.utc).isoformat(),
        sha256=file_hash(path), bytes=path.stat().st_size)
    write_json(request_path, record)
    return value, record


def window_params(region, layer):
    project = Transformer.from_crs(4326, 3857, always_xy=True)
    west, south, east, north = WINDOWS[region]
    xmin, ymin = project.transform(west, south)
    xmax, ymax = project.transform(east, north)
    envelope = dict(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
                    spatialReference=dict(wkid=3857))
    where = ('feature_display IN (725,726)' if layer == 35
             else 'Shape_Area > 0.0001')
    return dict(where=where, outSR=3347, geometry=json.dumps(envelope),
        geometryType='esriGeometryEnvelope', inSR=3857,
        spatialRel='esriSpatialRelIntersects')


def prepare_window(region, layer):
    folder = HERE / f'canvec_water_{layer}_{region}'
    folder.mkdir(parents=True, exist_ok=True)
    url = BASE + str(layer)
    metadata, metadata_request = fetch_json(url, dict(f='json'),
                                            folder / 'layer_metadata.json')
    advanced = metadata['advancedQueryCapabilities']
    assert metadata['geometryType'] == 'esriGeometryPolygon'
    assert metadata['maxRecordCount'] >= 1000
    assert advanced['supportsPagination'] and advanced['supportsOrderBy']
    oid = [field['name'] for field in metadata['fields']
           if field['type'] == 'esriFieldTypeOID']
    assert oid == ['OBJECTID']

    params = window_params(region, layer)
    ids, ids_request = fetch_json(url + '/query',
        dict(params, returnIdsOnly='true', f='json'),
        folder / 'expected_ids.json')
    if 'error' in ids or 'objectIds' not in ids:
        raise ValueError(f'Invalid CanVec ID response: {ids}')
    expected = sorted(ids['objectIds'] or [])
    assert len(expected) == len(set(expected))
    gate = dict(region=region, scale_layer=layer, count=len(expected),
        url=url + '/query', where=params['where'], spatial_query=params,
        output_crs='EPSG:3347', geometry_units='m',
        maximum_allowable_offset_m=20, service_metadata_sha256=(
            metadata_request['sha256']), expected_ids_sha256=(
            ids_request['sha256']), expected_ids=expected,
        supports_pagination=True, supports_order_by=True,
        count_outSR_matches_geometry_outSR=True, complete=False)
    write_json(folder / 'service_gate.json', gate)
    print('Verified service/count gate', region, layer, len(expected),
          flush=True)
    return folder, gate


def old_page_index(layer):
    scale = {7: '50k', 23: '250k', 35: '1m'}[layer]
    indexed = {}
    for folder in sorted(OLD.glob('canvec_water_' + scale + '*')):
        manifest = folder / 'download_manifest.json'
        if not manifest.exists():
            continue
        metadata = json.loads(manifest.read_text())
        if metadata.get('output_crs') != 'EPSG:3347':
            continue
        if metadata.get('maximum_allowable_offset_m') != 20:
            continue
        for page in metadata['pages']:
            source = folder / page['file']
            assert file_hash(source) == page['sha256']
            value = json.loads(source.read_text())
            ids = tuple(item['properties']['OBJECTID']
                        for item in value['features'])
            indexed[ids] = (source, manifest)
    return indexed


def download_page(folder, gate, offset, indexed):
    expected = gate['expected_ids'][offset:offset + 1000]
    params = dict(gate['spatial_query'], outFields='*',
        orderByFields='OBJECTID', resultOffset=offset,
        resultRecordCount=1000, returnGeometry='true',
        maxAllowableOffset=20, f='geojson')
    path = folder / f'page_{offset:06d}.geojson'
    request_path = path.with_suffix('.request.json')
    old = indexed.get(tuple(expected))
    if old and not path.exists():
        source, manifest = old
        shutil.copy2(source, path)
        record = dict(url=gate['url'], params=params,
            exact_response_url=None, sha256=file_hash(path),
            bytes=path.stat().st_size,
            reused_identical_sorted_OBJECTID_page=str(source),
            old_manifest=str(manifest),
            old_manifest_sha256=file_hash(manifest),
            note='Raw old response reused for exactly the same ordered '
                 'ID set, output CRS and geometry offset.')
        write_json(request_path, record)
    value, record = fetch_json(gate['url'], params, path)
    features = value['features']
    ids = [item['properties']['OBJECTID'] for item in features]
    assert ids == expected, (folder.name, offset, len(ids), len(expected))
    crs = value.get('crs', {}).get('properties', {}).get('name', '')
    assert crs.endswith('3347'), crs
    assert all(item.get('geometry', {}).get('type')
               in ['Polygon', 'MultiPolygon'] for item in features)
    print(folder.name, offset, len(ids), path.stat().st_size, flush=True)
    return dict(file=path.name, features=len(ids), sha256=file_hash(path),
                bytes=path.stat().st_size, request=record)


def complete_window(folder, gate, workers):
    indexed = old_page_index(gate['scale_layer']) if gate['count'] else {}
    offsets = range(0, gate['count'], 1000)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pages = list(pool.map(lambda offset: download_page(
            folder, gate, offset, indexed), offsets))

    actual = []
    for page in pages:
        value = json.loads((folder / page['file']).read_text())
        actual += [item['properties']['OBJECTID']
                   for item in value['features']]
    assert actual == gate['expected_ids']
    assert len(actual) == len(set(actual)) == gate['count']
    gate.update(complete=True, pages=pages,
        downloaded_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=file_hash(Path(__file__)),
        completeness='Actual unique ordered OBJECTID sequence equals the '
            'official returnIdsOnly response using the same outSR3347 '
            'and spatial/attribute query as all geometry pages.',
        role='Official inland-water source for full-partition refinement; '
             'raw downloads alone do not adopt any final domain.')
    write_json(folder / 'download_manifest.json', gate)
    print('Download verified complete', folder.name, gate['count'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts-only', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--regions', nargs='+', choices=WINDOWS,
                        default=list(WINDOWS))
    args = parser.parse_args()
    prepared = [prepare_window(region, layer) for region in args.regions
                for layer in LAYERS]
    if not args.counts_only:
        for folder, gate in prepared:
            complete_window(folder, gate, args.workers)


if __name__ == '__main__':
    main()
