"""Geodesic area QA using linear densification without topology operations."""
import numpy as np


def densify_ring(ring, spacing):
    """Densify native ring edges while preserving every input point."""
    points = np.asarray(ring.coords, dtype=float)[:, :2]
    edges = np.diff(points, axis=0)
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    counts = np.maximum(1, np.ceil(lengths / spacing).astype(np.int64))
    edge_ids = np.repeat(np.arange(len(edges)), counts)
    starts = np.repeat(np.r_[0, np.cumsum(counts)[:-1]], counts)
    fractions = (np.arange(len(edge_ids)) - starts) / counts[edge_ids]
    result = points[edge_ids] + fractions[:, None] * edges[edge_ids]
    return np.vstack([result, points[-1]])


def geodesic_area(geometry, inverse, geod, spacing):
    """Compute km² on an explicit ellipsoid without modifying the polygon."""
    if geometry.is_empty:
        return 0.
    if geometry.geom_type != 'Polygon':
        return sum(geodesic_area(part, inverse, geod, spacing)
                   for part in getattr(geometry, 'geoms', []))

    def ring_area(ring):
        points = densify_ring(ring, spacing)
        lon, lat = inverse.transform(points[:, 0], points[:, 1])
        area, _ = geod.polygon_area_perimeter(lon, lat)
        return abs(float(area))

    area = ring_area(geometry.exterior)
    area -= sum(ring_area(ring) for ring in geometry.interiors)
    if area < -1e-4:
        raise ValueError('Geodesic holes exceed their exterior ring area')
    return max(area, 0.) / 1e6
