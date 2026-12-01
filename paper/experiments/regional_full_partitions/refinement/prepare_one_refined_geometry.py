"""Prepare one passed refined region for later canonical geometry merging."""
import argparse
import hashlib
import json
from pathlib import Path

import shapely
from shapely.geometry import mapping

import prepare_refined_canada_geometry as geometry


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region', required=True)
    args = parser.parse_args()
    order = json.loads((HERE.parent / 'reuse_map.json').read_text())[
        'new_region_order']['Canada']
    if args.region not in order:
        raise ValueError('Unexpected new Canadian region')
    work = HERE / 'work' / args.region
    report = json.loads((work / 'refinement_report.json').read_text())
    path = work / 'refined_land.wkb'
    if not report['passed'] or not report['final_exact_mesh_coverage']:
        raise ValueError('Refined region has not passed its source gate')
    if hashlib.sha256(path.read_bytes()).hexdigest() != (
            report['refined_land_sha256']):
        raise ValueError('Passed refined geometry changed')
    feature = dict(type='Feature', properties=report['properties'],
                   geometry=mapping(shapely.from_wkb(path.read_bytes())))
    crs = dict(type='name', properties=dict(name='EPSG:3347'))
    geometry.worker((order.index(args.region), feature, crs))


if __name__ == '__main__':
    main()
