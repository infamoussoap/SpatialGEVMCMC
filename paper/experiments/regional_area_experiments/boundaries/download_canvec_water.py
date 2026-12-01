"""Download bounded, paginated official Canadian inland-water polygons."""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import requests
from pyproj import Transformer


HERE = Path(__file__).resolve().parent
RAW = HERE / 'raw' / 'canvec_water_1m'
URL = ('https://egisp.dfo-mpo.gc.ca/arcgis/rest/services/Basemaps/'
       'Canvec_En/MapServer/35/query')
WHERE = ('feature_display IN (725,726) AND political_division IN '
         '(92,94,95,96,97,101,103,239,105,20)')
EXTRA = {}


def download_page(offset):
    path = RAW / f'page_{offset:06d}.geojson'
    params = dict(where=WHERE, outFields='*', outSR=3347,
                  orderByFields='OBJECTID', resultOffset=offset,
                  resultRecordCount=1000, returnGeometry='true',
                  maxAllowableOffset=20, f='geojson')
    params.update(EXTRA)
    if not path.exists():
        response = requests.get(URL, params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
        if 'features' not in data:
            raise ValueError(data)
        path.write_bytes(response.content)

    data = json.loads(path.read_text())
    print(offset, len(data['features']), path.stat().st_size, flush=True)
    return dict(file=path.name, features=len(data['features']),
                bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    global RAW, URL, WHERE, EXTRA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer', type=int, choices=[7, 23, 35], default=35)
    parser.add_argument('--region', choices=['atlantic', 'prairies'])
    args = parser.parse_args()
    if args.layer != 35:
        if not args.region:
            parser.error('Detailed layers need --region')
        scale = '50k' if args.layer == 7 else '250k'
        RAW = HERE / 'raw' / f'canvec_water_{scale}_{args.region}'
        URL = URL.replace('/35/', f'/{args.layer}/')
        WHERE = 'Shape_Area > 0.0001'
        windows = dict(atlantic=(-68, 43, -51, 61),
                       prairies=(-120, 49, -88, 61))
        window = windows[args.region]
        project = Transformer.from_crs(4326, 3857, always_xy=True)
        xmin, ymin = project.transform(*window[:2])
        xmax, ymax = project.transform(*window[2:])
        envelope = dict(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
                        spatialReference=dict(wkid=3857))
        EXTRA = dict(geometry=json.dumps(envelope),
                     geometryType='esriGeometryEnvelope', inSR=3857)

    RAW.mkdir(parents=True, exist_ok=True)
    count_params = dict(where=WHERE, returnIdsOnly='true', outSR=3347,
                        f='json')
    count_params.update(EXTRA)
    response = requests.get(URL, params=count_params, timeout=60)
    response.raise_for_status()
    expected_ids = response.json()['objectIds']
    count = len(expected_ids)
    print('Expected polygon count', count, flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        pages = list(pool.map(download_page, range(0, count, 1000)))

    features = []
    for page in pages:
        features.extend(json.loads((RAW / page['file']).read_text())[
            'features'])
    ids = [f['properties']['OBJECTID'] for f in features]
    if (len(features) != count or len(set(ids)) != count
            or set(ids) != set(expected_ids)):
        raise ValueError('Incomplete or duplicate water polygon download')

    manifest = dict(downloaded_utc=datetime.now(timezone.utc).isoformat(),
                    url=URL, where=WHERE, count=count, pages=pages,
                    output_crs='EPSG:3347', geometry_units='m',
                    expected_ids=expected_ids,
                    completeness='Actual unique OBJECTID set equals the '
                                 'official returnIdsOnly response using '
                                 'the same output CRS as geometry queries.',
                    maximum_allowable_offset_m=20,
                    spatial_query=EXTRA, scale_layer=args.layer,
                    role='Investigation of GSHHG inland-water omissions; '
                         'not automatically adopted as final mask')
    (RAW / 'download_manifest.json').write_text(json.dumps(manifest,
                                                         indent=2))
    print('Download verified complete', count, flush=True)


if __name__ == '__main__':
    main()
