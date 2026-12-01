"""Controlled coverage simplification for the Canadian integration domain."""
import time

import shapely

import region_geometry as geometry


METHOD = 'Topology-preserving coverage Visvalingam-Whyatt'
TOLERANCE_MEANING = ('Square root of removed-triangle area in native '
                     'meters; not a maximum vertex displacement')


def simplify_region(region, initial_m):
    """Apply the base validity, topology-count and area-change gates."""
    if not region.is_valid or region.area <= 0:
        raise ValueError('Invalid original Canadian region')
    counts = geometry.topology_counts(region)
    original_area = region.area
    original_vertices = int(shapely.get_num_coordinates(region))
    history = []
    tolerance = initial_m

    for _ in range(15):
        started = time.perf_counter()
        candidate = shapely.coverage_simplify(region, tolerance)
        valid = bool(candidate.is_valid)
        preserved = geometry.topology_counts(candidate) == counts
        row = dict(method=METHOD, tolerance_m=tolerance,
            tolerance_meaning=TOLERANCE_MEANING,
            valid=valid, topology_preserved=preserved,
            original_vertices=original_vertices,
            candidate_vertices=int(shapely.get_num_coordinates(candidate)))
        if valid and preserved:
            difference, grid, error = geometry.comparison_area(
                region, candidate)
            fraction = (difference + error) / original_area
            row.update(symmetric_difference_fraction=float(fraction),
                comparison_precision_grid_m=grid,
                comparison_rounding_area_allowance_m2=error)
        else:
            fraction = float('inf')
            row['reason'] = 'Validity or positive component/hole counts failed'
        accepted = fraction <= geometry.SIMPLIFY_TOLERANCE
        row.update(accepted=accepted, seconds=time.perf_counter() - started)
        history.append(row)
        print('Canada coverage simplification', row, flush=True)
        if accepted:
            return candidate, history
        tolerance /= 2

    history.append(dict(method='Original polygon fallback', tolerance_m=0.,
        symmetric_difference_fraction=0., topology_preserved=True,
        valid=True, accepted=True))
    return region, history
