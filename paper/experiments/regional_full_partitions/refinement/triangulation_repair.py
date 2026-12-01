"""Preserve clipped polygons when GEOS constrained triangulation fails."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import GeometryCollection, Polygon


GEOS_CDT = shapely.constrained_delaunay_triangles
REPAIRS = []
OUTPUT = None


def polygon_parts(geometry):
    pending = [geometry]
    while pending:
        item = pending.pop()
        if item.is_empty:
            continue
        if item.geom_type == 'Polygon' and item.area > 0.:
            yield item
        elif hasattr(item, 'geoms'):
            pending.extend(item.geoms)
        elif item.area != 0.:
            raise ValueError('Discarded triangulation fragment has area')


def orientation(first, middle, last):
    a, b, c = [[Fraction(float(x)) for x in point]
               for point in [first, middle, last]]
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def clean_ring(ring):
    points = [tuple(point) for point in ring.coords[:-1]]
    points = [p for i, p in enumerate(points)
              if p != points[i - 1]]
    changed = True
    while changed and len(points) > 3:
        keep = []
        changed = False
        for index, middle in enumerate(points):
            first, last = points[index - 1], points[(index + 1) % len(points)]
            between = all(min(a, c) <= b <= max(a, c)
                          for a, b, c in zip(first, middle, last))
            if between and orientation(first, middle, last) == 0:
                changed = True
            else:
                keep.append(middle)
        if len(keep) < 3:
            break
        points = keep
    if len(points) < 3:
        raise ValueError('Ring cleanup would remove a positive polygon')
    return points


def clean_polygon(polygon):
    cleaned = Polygon(clean_ring(polygon.exterior),
                       [clean_ring(ring) for ring in polygon.interiors])
    if not cleaned.equals(polygon):
        raise ValueError('Exact ring cleanup changed the clipped set')
    return cleaned


def convex_fan(polygon):
    if polygon.interiors:
        raise ValueError('A Delaunay-clipped face unexpectedly retains holes')
    points = clean_ring(polygon.exterior)
    signs = [orientation(points[i - 1], points[i],
                         points[(i + 1) % len(points)])
             for i in range(len(points))]
    nonzero = [value for value in signs if value != 0]
    if not nonzero or any(value * nonzero[0] < 0 for value in nonzero):
        raise ValueError('A Delaunay-clipped piece is not convex')
    triangles = [Polygon([points[0], points[i], points[i + 1]])
                 for i in range(1, len(points) - 1)]
    if any(item.area <= 0. for item in triangles):
        raise ValueError('Convex fan produced a nonpositive triangle')
    return triangles


def verify_triangles(source, triangles):
    if not triangles:
        raise ValueError('A positive clipped polygon has no triangles')
    for triangle in triangles:
        if (triangle.geom_type != 'Polygon' or triangle.interiors
                or len(triangle.exterior.coords) != 4
                or triangle.area <= 0.):
            raise ValueError('Invalid repair triangle')
    union = shapely.union_all(triangles)
    difference = source.symmetric_difference(union).area
    total_area = sum(item.area for item in triangles)
    overlap = abs(total_area - union.area)
    tolerance = max(2e-8 * source.area, 64 * np.spacing(source.area))
    if difference > tolerance or overlap > tolerance:
        raise ValueError('Repair changed polygon coverage or overlaps')
    if abs(total_area - source.area) > tolerance:
        raise ValueError('Repair changed positive polygon area')
    return dict(source_area_km2=source.area,
        triangle_area_km2=total_area,
        symmetric_difference_area_km2=difference,
        overlap_area_km2=overlap, tolerance_km2=tolerance,
        minimum_triangle_area_km2=min(item.area for item in triangles),
        triangles=len(triangles), positive_polygons_dropped=False)


def translate_geometry(geometry, origin, inverse=False):
    offset = origin if inverse else -origin
    return shapely.transform(geometry, lambda points: points + offset)


def triangulate_polygon(polygon):
    try:
        return GEOS_CDT(polygon)
    except shapely.errors.GEOSException as error:
        original_error = str(error)
    index = len(REPAIRS)
    source_hash = hashlib.sha256(shapely.to_wkb(polygon)).hexdigest()
    if OUTPUT is not None:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / f'failed_piece_{index:04d}.wkb').write_bytes(
            shapely.to_wkb(polygon))
    attempts = []
    if not polygon.interiors and len(polygon.exterior.coords) == 4:
        candidates = [('exact original triangle', [polygon])]
    else:
        candidates = []
    cleaned = clean_polygon(polygon)
    try:
        result = GEOS_CDT(cleaned)
        candidates.append(('exact duplicate/collinear cleanup',
                            list(polygon_parts(result))))
    except shapely.errors.GEOSException as error:
        attempts.append(str(error))
    origin = np.asarray(cleaned.exterior.coords[0])
    local = translate_geometry(cleaned, origin)
    roundtrip = translate_geometry(local, origin, inverse=True)
    if not np.array_equal(shapely.get_coordinates(roundtrip),
                          shapely.get_coordinates(cleaned)):
        raise ValueError('Local-coordinate transformation lost source bits')
    try:
        result = GEOS_CDT(local)
        triangles = [translate_geometry(item, origin, inverse=True)
                     for item in polygon_parts(result)]
        candidates.append(('bit-exact local-coordinate CDT', triangles))
    except shapely.errors.GEOSException as error:
        attempts.append(str(error))
    for method, triangles in candidates:
        try:
            audit = verify_triangles(polygon, triangles)
            break
        except ValueError as error:
            attempts.append(str(error))
    else:
        triangles = []
        for face in polygon_parts(shapely.delaunay_triangles(local)):
            intersection = shapely.intersection(face, local)
            for part in polygon_parts(intersection):
                triangles.extend(convex_fan(part))
        triangles = [translate_geometry(item, origin, inverse=True)
                     for item in triangles]
        audit = verify_triangles(polygon, triangles)
        method = 'local unconstrained Delaunay, exact clipping and convex fan'
    audit.update(method=method, original_error=original_error,
        source_wkb_sha256=source_hash, attempts=attempts,
        source_vertices=int(shapely.get_num_coordinates(polygon)),
        source_holes=len(polygon.interiors))
    REPAIRS.append(audit)
    if OUTPUT is not None:
        (OUTPUT / 'repairs.json').write_text(json.dumps(REPAIRS, indent=2)
                                           + '\n')
    print('Verified triangulation repair', index, method, audit, flush=True)
    return GeometryCollection(triangles)
