"""Create the documented GSHHG mapped-land mask in native meters."""
import hashlib
import json
from pathlib import Path

from pyproj import Transformer
import shapefile
import shapely
from shapely.geometry import box, shape

from audit_mesh_coverage import OLD, valid_polygonal, write_json


HERE = Path(__file__).resolve().parent
GRID = .001


def polygonal(geometry):
    if geometry.is_empty:
        return shapely.Polygon()
    if geometry.geom_type in ['Polygon', 'MultiPolygon'] and geometry.is_valid:
        return geometry
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    pending, parts = [geometry], []
    while pending:
        part = pending.pop()
        if part.is_empty:
            continue
        if part.geom_type == 'Polygon' and part.area > 0.:
            parts.append(part)
        elif hasattr(part, 'geoms'):
            pending.extend(part.geoms)
        elif part.area != 0.:
            raise ValueError('Nonpolygonal mask component has positive area')
    if not parts:
        return shapely.Polygon()
    candidate = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)
    return candidate if candidate.is_valid else shapely.union_all(parts)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def common_mask(geometries, country, crs):
    folder = HERE / 'mask_cache' / country
    folder.mkdir(parents=True, exist_ok=True)
    domain = shapely.union_all(shapely.set_precision(geometries, GRID),
                               grid_size=GRID)
    inverse = Transformer.from_crs(crs, 4326, always_xy=True)
    forward = Transformer.from_crs(4326, crs, always_xy=True)
    geographic = shapely.transform(domain, inverse.transform,
                                   interleaved=False)
    west, south, east, north = geographic.bounds
    window = (west - 1., south - 1., east + 1., min(89., north + 1.))
    clipping_box = shapely.segmentize(box(*window), .02)
    counts, levels, source_records, repairs = {}, {}, [], []
    for level in [1, 2, 3, 4]:
        source = OLD / 'raw/GSHHS_shp/h' / f'GSHHS_h_L{level}.shp'
        pieces = []
        with shapefile.Reader(str(source)) as reader:
            for index, item in enumerate(reader.iterShapes(bbox=window)):
                geographic_part = polygonal(shape(item.__geo_interface__))
                geographic_part = polygonal(geographic_part.intersection(
                    clipping_box))
                if geographic_part.is_empty:
                    continue
                native = shapely.transform(geographic_part, forward.transform,
                                            interleaved=False)
                fixed = polygonal(native)
                if not native.is_valid:
                    repairs.append(dict(level=level, selected_index=index,
                        area_before_m2=native.area, area_after_m2=fixed.area))
                rounded = polygonal(shapely.set_precision(fixed, GRID))
                if not rounded.is_empty:
                    pieces.append(rounded)
        levels[level] = polygonal(shapely.union_all(pieces, grid_size=GRID))
        path = folder / f'level_{level}.wkb'
        path.write_bytes(shapely.to_wkb(levels[level]))
        counts[level] = len(pieces)
        source_records.append(dict(level=level, path=str(source),
                                   sha256=digest(source)))
        print(country, 'GSHHG level', level, 'ready', len(pieces), flush=True)

    coast = polygonal(shapely.intersection(domain, levels[1], grid_size=GRID))
    water = shapely.difference(levels[2], levels[3], grid_size=GRID)
    water = shapely.union_all([water, levels[4]], grid_size=GRID)
    water = polygonal(shapely.intersection(water, domain, grid_size=GRID))
    for key, geometry in [('coast', coast), ('water', water)]:
        (folder / f'{key}.wkb').write_bytes(shapely.to_wkb(geometry))
    metadata = dict(country=country, crs=f'EPSG:{crs}', native_units='m',
        selected_counts=counts, source_records=source_records,
        precision_grid_m=GRID, projection_repairs=repairs,
        definition='Official footprints intersected with GSHHG h L1 '
                   'land, minus L2 lakes plus L3 islands minus L4 ponds.',
        complete_dry_land_inventory=False,
        note='Mapped lake/coast data are dated and omit smaller water '
             'bodies; every inference method uses the same saved domain.')
    write_json(folder / 'manifest.json', metadata)
    return coast, water, metadata
