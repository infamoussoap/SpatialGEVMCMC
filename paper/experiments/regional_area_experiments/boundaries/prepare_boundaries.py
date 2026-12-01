"""Prepare official regional footprints with a common land and lake mask."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pyproj import Geod, Transformer
import shapefile
import shapely
from shapely.geometry import box, mapping, shape
from shapely.ops import transform


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = HERE / 'raw'
CRS = {'UK': 27700, 'France': 2154, 'Canada': 3347}
REGIONS = {
    'UK': [('scotland', 'Scotland', ['S92000003']),
           ('england', 'England', ['E92000001']),
           ('wales', 'Wales', ['W92000004']),
           ('northern_ireland', 'Northern Ireland', ['N92000002'])],
    'France': [('hauts_de_france', 'Hauts-de-France', ['32']),
               ('provence_alpes_cote_d_azur',
                "Provence-Alpes-Côte d'Azur", ['93'])],
    'Canada': [('atlantic', 'Atlantic', ['10', '11', '12', '13']),
               ('prairies', 'Prairies', ['46', '47', '48'])]}
SOURCES = {
    'UK': dict(file='uk_ons_2024_bgc.geojson',
        organization='Office for National Statistics',
        title='Countries (December 2024) Boundaries UK BGC',
        source_date='2024-12', license='Open Government Licence v3.0',
        url='https://services1.arcgis.com/ESMARspQHYMw9BZ9/ArcGIS/rest/'
            'services/Countries_December_2024_Boundaries_UK_BGC/'
            'FeatureServer/0/query?where=1%3D1&outFields=*&outSR=27700'
            '&f=geojson',
        reference='https://geoportal.statistics.gov.uk/',
        generalization='ONS BGC: 20 m, coastline clipped at mean high water'),
    'France': dict(file='france_sandre_2025.zip',
        organization='Sandre / IGN / INSEE',
        title='Régions administratives au 1er janvier 2025',
        source_date='2025-01-01',
        license='Licence Ouverte / Open Licence version 2.0',
        url='https://services.sandre.eaufrance.fr/telechargement/geo/'
            'COM/Region/2025/Region2025_FRA-geojson.zip',
        reference='https://www.data.gouv.fr/datasets/'
                  'regions-administratives-au-1er-janvier-2025',
        generalization='No additional simplification; IGN ADMIN EXPRESS '
                       'COG 2025 distributed by Sandre'),
    'Canada': dict(file='canada_statcan_2021_cbf.geojson',
        organization='Statistics Canada',
        title='2021 Census Cartographic Boundary Files, provinces',
        source_date='2021-01-01',
        license='Open Government Licence - Canada',
        url='https://geo.statcan.gc.ca/geo_wa/rest/services/2021/'
            'Cartographic_boundary_files/MapServer/0/query',
        reference='https://www150.statcan.gc.ca/n1/pub/92-160-g/'
                  '92-160-g2021002-eng.htm',
        query=dict(where="PRUID IN ('10','11','12','13','46','47','48')",
                   outFields='*', outSR=3347, maxAllowableOffset=20,
                   f='geojson'),
        generalization='Official REST query with maximum allowable '
                       'offset 20 m; no subsequent simplification')}
GEOD = Geod(ellps='WGS84')
REPAIRS = []
PRESERVED = []
PREPARATION_DECISIONS = [
    dict(question='What areal domain is represented by the boundaries?',
         evidence='Official administrative footprints can include inland '
                  'water; the Canadian CBF erases coastal hydrography only.',
         decision='Use the same GSHHG L1/L2/L3/L4 mapped-land definition '
                  'for every requested region.',
         outcome='Save both original footprints and masked polygons; '
                 'report coastal and inland-water removals separately.'),
    dict(question='Should Census LANDAREA replace the geometric denominator?',
         evidence='Canadian Census LANDAREA attributes differ from the '
                  'physical area of the mapped polygons.',
         decision='Use the physical area of the actual integration polygon.',
         outcome='Published LANDAREA is retained for audit only; no '
                 'incompatible normalization is performed.'),
    dict(question='How should the failed Canadian projected union be fixed?',
         evidence='The first L1 pass encountered a GEOS topology conflict. '
                  'A make_valid repair failed the area-change guard.',
         decision='Reject that repair and densify geographic clipping-box '
                  'edges before projection.',
         outcome='The final pass completed with valid geometries and no '
                 'polygon repairs. Artificial clipping edges stay outside '
                 'the region domain.'),
    dict(question='Can completed UK and France geometry caches remain valid?',
         evidence='The densified clipping window does not change either '
                  'country geometry; symmetric differences are zero.',
         decision='Preserve their final GeoJSON files byte for byte.',
         outcome='The preserve-unchanged run retained the exact files while '
                 'completing Canada and the global manifest.'),
    dict(question='Does the common mask represent all contemporary dry land?',
         evidence='GSHHG documents dated lake sources and omitted small '
                  'features; residual Canadian areas exceed LANDAREA.',
         decision='Call this the mapped-land domain and state its limits.',
         outcome='Do not describe these polygons as exhaustive dry-land '
                 'inventories or infer the cause of residual discrepancies.')]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False) + '\n')
    temporary.replace(path)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def polygons_only(geometry):
    if geometry.geom_type in ['Polygon', 'MultiPolygon']:
        return geometry
    parts = [part for part in shapely.get_parts(geometry)
             if part.geom_type in ['Polygon', 'MultiPolygon']]
    return shapely.union_all(parts)


def clean_geometry(geometry):
    if not geometry.is_valid:
        geometry = polygons_only(shapely.make_valid(geometry))
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError('Invalid regional polygon')
    return geometry


def physical_area(geometry, crs):
    geometry = polygons_only(geometry)
    dense = shapely.segmentize(geometry, max_segment_length=5000.)
    to_geo = Transformer.from_crs(crs, 4326, always_xy=True)
    geographic = transform(to_geo.transform, dense)
    geographic = shapely.orient_polygons(geographic, exterior_cw=False)
    return abs(GEOD.geometry_area_perimeter(geographic)[0]) / 1e6


def feature_collection(features, crs):
    return dict(type='FeatureCollection',
        crs=dict(type='name', properties=dict(name=f'EPSG:{crs}')),
        features=features)


def administrative_regions():
    records = {}
    for country in ['UK', 'France', 'Canada']:
        path = RAW / SOURCES[country]['file']
        if country == 'France':
            with ZipFile(path) as archive:
                raw = json.loads(archive.read('Region2025.geojson'))
            source_crs, code = 4326, 'CdRegion'
        else:
            raw = read_json(path)
            source_crs = CRS[country]
            code = 'CTRY24CD' if country == 'UK' else 'PRUID'
        lookup = {item['properties'][code]: item for item in raw['features']}
        country_rows = []
        for region_id, name, codes in REGIONS[country]:
            members = [clean_geometry(shape(lookup[item]['geometry']))
                       for item in codes]
            geometry = clean_geometry(shapely.union_all(members))
            if source_crs != CRS[country]:
                project = Transformer.from_crs(source_crs, CRS[country],
                                                always_xy=True)
                geometry = clean_geometry(transform(project.transform,
                                                      geometry))
            props = dict(country=country, region_id=region_id, region=name,
                source_codes=codes, geometry_units='m',
                source_title=SOURCES[country]['title'],
                area_domain='Official administrative footprint before '
                            'the common land and inland-water mask')
            if country == 'Canada':
                props['member_provinces'] = [
                    lookup[item]['properties']['PRENAME'] for item in codes]
                props['published_land_area_km2'] = sum(
                    lookup[item]['properties']['LANDAREA'] for item in codes)
            country_rows.append(dict(type='Feature', properties=props,
                                      geometry=mapping(geometry)))
        write_json(HERE / f'{country}_administrative.geojson',
                   feature_collection(country_rows, CRS[country]))
        records[country] = country_rows
        del raw
    return records


def extract_hydrography():
    archive_path = RAW / 'gshhg-shp-2.3.7.zip'
    selected = {}
    with ZipFile(archive_path) as archive:
        for name in ['README.TXT', 'LICENSE.TXT', 'GSHHS_shp/README.TXT']:
            target = RAW / 'gshhg_documentation' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
        for level in [1, 2, 3, 4]:
            prefix = f'GSHHS_shp/h/GSHHS_h_L{level}'
            for suffix in ['.shp', '.shx', '.dbf', '.prj']:
                name = prefix + suffix
                target = RAW / name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(name))
            selected[level] = RAW / (prefix + '.shp')
    return selected


def land_and_water(rows, country, hydrography):
    inverse = Transformer.from_crs(CRS[country], 4326, always_xy=True)
    project = Transformer.from_crs(4326, CRS[country], always_xy=True)
    domain = shapely.union_all([shape(row['geometry']) for row in rows])
    geographic = transform(inverse.transform, domain)
    west, south, east, north = geographic.bounds
    window = (west - 1, south - 1, east + 1, north + 1)
    bounds = shapely.segmentize(box(*window), max_segment_length=.02)
    levels, counts = {}, {}
    for level, path in hydrography.items():
        pieces = []
        with shapefile.Reader(str(path)) as reader:
            for polygon in reader.iterShapes(bbox=window):
                geometry = clean_geometry(shape(polygon.__geo_interface__))
                geometry = geometry.intersection(bounds)
                if not geometry.is_empty:
                    projected = transform(project.transform, geometry)
                    if not projected.is_valid:
                        fixed = clean_geometry(projected)
                        difference = abs(fixed.area - projected.area)
                        tolerance = max(1., abs(projected.area) * 1e-10)
                        if difference > tolerance:
                            raise ValueError('Non-negligible polygon repair')
                        REPAIRS.append(dict(country=country, level=level,
                            stage='after projection to native mesh CRS',
                            before_area_m2=projected.area,
                            after_area_m2=fixed.area,
                            absolute_area_change_m2=difference,
                            tolerance_m2=tolerance,
                            repair='shapely.make_valid; polygon parts only'))
                        projected = fixed
                    pieces.append(projected)
        counts[str(level)] = len(pieces)
        levels[level] = shapely.union_all(pieces)
    water = levels[2].difference(levels[3]).union(levels[4])
    coast = polygons_only(domain.intersection(levels[1]))
    return polygons_only(water.intersection(domain)), coast, counts


def coverage_rows(country, administrative, masked, coast):
    with np.load(ROOT / 'mesh' / country / 'mesh.npz') as mesh:
        vertices = mesh['vertices'] * 1000.
        triangles = mesh['triangles']
    union = shapely.union_all(shapely.polygons(vertices[triangles]))
    rows = []
    for original, target in zip(administrative, masked):
        geometry = shape(target['geometry'])
        original = shape(original['geometry'])
        covered = polygons_only(geometry.intersection(union))
        full = physical_area(geometry, CRS[country])
        inside = physical_area(covered, CRS[country])
        administrative_area = physical_area(original, CRS[country])
        coastal_area = physical_area(original.intersection(coast),
                                      CRS[country])
        lake_only_area = target['properties'].pop('lake_only_area_km2')
        props = target['properties']
        row = dict(country=country, region_id=props['region_id'],
            region=props['region'], projected_crs=f'EPSG:{CRS[country]}',
            geometry_units='m',
            official_footprint_area_km2=administrative_area,
            lake_only_area_km2=lake_only_area,
            masked_coastal_area_km2=administrative_area - coastal_area,
            masked_inland_water_area_km2=coastal_area - full,
            total_masked_area_km2=administrative_area - full,
            full_region_area_km2=full, mesh_covered_area_km2=inside,
            mesh_uncovered_area_km2=max(0., full - inside),
            mesh_covered_fraction=inside / full,
            projected_full_area_km2=geometry.area / 1e6,
            published_land_area_km2=props.get('published_land_area_km2'))
        props.update(full_region_area_km2=full,
                     mesh_covered_area_km2=inside,
                     mesh_covered_fraction=inside / full)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--administrative-only', action='store_true')
    parser.add_argument('--preserve-unchanged', nargs='*', choices=CRS,
                         default=[])
    args = parser.parse_args()
    originals = administrative_regions()
    if args.administrative_only:
        print('Saved official administrative region footprints.')
        return

    hydrography = extract_hydrography()
    coverage, counts = [], {}
    for country, rows in originals.items():
        water, coast, count = land_and_water(rows, country, hydrography)
        counts[country] = count
        masked = []
        for row in rows:
            original = shape(row['geometry'])
            lake_only_area = physical_area(original.difference(water),
                                           CRS[country])
            domain = clean_geometry(original.intersection(coast)
                                     .difference(water))
            props = dict(row['properties'])
            props['area_domain'] = ('Official administrative footprint '
                'intersected with GSHHG high-resolution L1 land, removing '
                'L2 lakes, restoring L3 islands and removing L4 ponds')
            props['lake_only_area_km2'] = lake_only_area
            masked.append(dict(type='Feature', properties=props,
                                geometry=mapping(domain)))
        coverage.extend(coverage_rows(country, rows, masked, coast))
        path = HERE / f'{country}_regions.geojson'
        if country in args.preserve_unchanged and path.exists():
            existing = read_json(path)['features']
            differences = []
            for new, old in zip(masked, existing):
                assert new['properties']['region_id'] == (
                    old['properties']['region_id'])
                difference = shape(new['geometry']).symmetric_difference(
                    shape(old['geometry'])).area
                if difference > .01:
                    raise ValueError('Requested preserved geometry changed')
                differences.append(difference)
            PRESERVED.append(dict(country=country,
                byte_for_byte_preserved=True,
                symmetric_difference_areas_m2=differences))
        else:
            write_json(path, feature_collection(masked, CRS[country]))
        print(country, 'land mask and mesh coverage complete', flush=True)

    with (HERE / 'mesh_coverage.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage[0]))
        writer.writeheader()
        writer.writerows(coverage)
    source_records = {country: dict(source,
        sha256=file_hash(RAW / source['file']),
        bytes=(RAW / source['file']).stat().st_size)
        for country, source in SOURCES.items()}
    manifest = dict(prepared_utc=datetime.now(timezone.utc).isoformat(),
        sources=source_records,
        mask=dict(dataset='GSHHG v2.3.7', resolution='high (h)',
            levels='L1 land minus L2 lakes plus L3 islands minus L4 ponds',
            url='https://github.com/GenericMappingTools/gshhg-gmt/releases/'
                'download/2.3.7/gshhg-shp-2.3.7.zip',
            source_reference='https://www.soest.hawaii.edu/wessel/gshhg/',
            level_reference='https://www.ngdc.noaa.gov/mgg/shorelines/'
                            'shorelines.html',
            license='GNU Lesser General Public License',
            sha256=file_hash(RAW / 'gshhg-shp-2.3.7.zip'),
            selected_polygon_counts=counts,
            limitations='The mapped lake mask is a dated cartographic '
                'representation, not an exhaustive contemporary inventory '
                'of all small water bodies or rivers. Coastal land and '
                'islands must be represented by both the official '
                'administrative boundary and the GSHHG high-resolution '
                'L1 land layer; newer coastal changes and very small '
                'islands may therefore be omitted.'),
        files={country: dict(path=f'{country}_regions.geojson',
            administrative_path=f'{country}_administrative.geojson',
            crs=f'EPSG:{CRS[country]}', units='m',
            sha256=file_hash(HERE / f'{country}_regions.geojson'))
            for country in CRS},
        coverage=coverage,
        area_method='WGS84 ellipsoidal polygon area after densifying '
                    'projected segments to at most 5 km and inverse '
                    'projection; polygon ring orientation normalized.',
        mesh_units='km in saved mesh; converted to m for intersections',
        normalization='Coverage is recorded explicitly. No automatic '
                      'renormalization or full-region extrapolation is done.',
        polygon_repairs=REPAIRS,
        preserved_output_files=PRESERVED,
        projection_clipping='Geographic clipping rectangle is densified '
            'to at most 0.02 degrees before projection. This prevents '
            'long artificial bounding-box edges from becoming projected '
            'chords that cross the Canadian interior.',
        preparation_decisions=PREPARATION_DECISIONS,
        inputs_unchanged=True, generator_sha256=file_hash(Path(__file__)))
    write_json(HERE / 'regions_manifest.json', manifest)
    print(json.dumps(coverage, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
