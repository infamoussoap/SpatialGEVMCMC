"""Area-only ring densification without global polygon topology repair."""
import numpy as np
from pyproj import Geod, Transformer
import shapely


GEOD = Geod(ellps='WGS84')


def dense_ring(ring, max_segment_length=5000.):
    """Insert collinear native-coordinate points; preserve ring endpoints."""
    coordinates = np.asarray(ring.coords)
    differences = np.diff(coordinates, axis=0)
    lengths = np.linalg.norm(differences[:, :2], axis=1)
    counts = np.maximum(1, np.ceil(lengths / max_segment_length).astype(int))
    if np.all(counts == 1):
        return coordinates

    indices = np.repeat(np.arange(len(counts)), counts)
    offsets = np.repeat(np.cumsum(np.r_[0, counts[:-1]]), counts)
    fractions = (np.arange(np.sum(counts)) - offsets) / counts[indices]
    points = coordinates[indices] + fractions[:, None] * differences[indices]
    return np.vstack([points, coordinates[-1]])


def densify_rings(geometry, max_segment_length=5000.):
    """Densify valid Polygon/MultiPolygon rings without repair or union.

    This returns a new area-measurement geometry; the saved input geometry
    remains unchanged. Spacing is in native projected coordinate units.
    """
    if geometry.is_empty:
        return geometry
    if geometry.geom_type not in ['Polygon', 'MultiPolygon']:
        raise ValueError('Area densification needs polygonal geometry')

    polygons = []
    for part in shapely.get_parts(geometry):
        exterior = dense_ring(part.exterior, max_segment_length)
        holes = [dense_ring(ring, max_segment_length)
                 for ring in part.interiors]
        polygons.append(shapely.Polygon(exterior, holes))
    if geometry.geom_type == 'Polygon':
        return polygons[0]
    return shapely.MultiPolygon(polygons)


def geodesic_area(geometry, crs, max_segment_length=5000.):
    """Measure WGS84 square kilometers after native linear densification."""
    if geometry.is_empty:
        return 0.
    if geometry.geom_type not in ['Polygon', 'MultiPolygon']:
        raise ValueError('Physical area needs polygonal geometry')

    project = Transformer.from_crs(crs, 4326, always_xy=True)
    total = 0.
    for part in shapely.get_parts(geometry):
        areas = []
        for ring in [part.exterior] + list(part.interiors):
            points = dense_ring(ring, max_segment_length)
            longitude, latitude = project.transform(points[:, 0], points[:, 1])
            area, _ = GEOD.polygon_area_perimeter(longitude, latitude)
            areas.append(abs(area))
        total += areas[0] - sum(areas[1:])
    return total / 1e6
