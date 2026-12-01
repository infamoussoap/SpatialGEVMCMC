"""Prepare controlled Canadian geometry with ring-wise geodesic area QA."""
import os
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '2'

from contextlib import contextmanager
import json
from pathlib import Path

import shapely
from shapely.geometry import MultiPolygon, Polygon

import region_geometry as geometry
import canada_coverage
import ring_area


HERE = Path(__file__).resolve().parent
BASE_PROJECTION = geometry.AreaProjection


class RingAreaProjection(BASE_PROJECTION):
    """Keep native projection/Jacobian calculations with ring-wise area QA."""

    def area(self, geometry_m, segment_m=2500.):
        return ring_area.geodesic_area(geometry_m, self.inverse,
                                       self.geod, segment_m)


@contextmanager
def override_area():
    saved = geometry.AreaProjection
    geometry.AreaProjection = RingAreaProjection
    try:
        yield
    finally:
        geometry.AreaProjection = saved


@contextmanager
def override_simplification():
    saved = geometry.simplify_region
    geometry.simplify_region = canada_coverage.simplify_region
    try:
        yield
    finally:
        geometry.simplify_region = saved


def equivalence_audit():
    first = Polygon([(3000000, 1000000), (3270000, 1000000),
                     (3270000, 1140000), (3000000, 1140000)], holes=[
        [(3040000, 1040000), (3080000, 1040000),
         (3080000, 1080000), (3040000, 1080000)]])
    island = Polygon([(3300000, 1000000), (3300100, 1000000),
                      (3300000, 1000100)])
    cases = [first, shapely.reverse(first), MultiPolygon([first, island])]
    original, revised = BASE_PROJECTION(3347), RingAreaProjection(3347)
    comparisons = []
    for index, polygon in enumerate(cases):
        before = polygon.wkb
        for spacing in [2500., 5000.]:
            old = original.area(polygon, spacing)
            new = revised.area(polygon, spacing)
            relative = abs(new - old) / old
            if relative > 1e-10:
                raise ValueError('Ring-wise geodesic area failed equivalence')
            comparisons.append(dict(case=index, spacing_m=spacing,
                original_km2=old, ringwise_km2=new,
                relative_difference=relative))
        if before != polygon.wkb:
            raise ValueError('Area QA modified polygon coordinates')
    return dict(passed=True, comparisons=comparisons,
        maximum_relative_difference=max(row['relative_difference']
                                        for row in comparisons),
        original_polygon_coordinates_preserved=True,
        numerical_arrays_algorithm_changed=False)


def provenance():
    return dict(base_sha256=geometry.file_hash(Path(geometry.__file__)),
        wrapper_sha256=geometry.file_hash(Path(__file__)),
        helper_sha256=geometry.file_hash(Path(ring_area.__file__)),
        operation='Ring-wise native linear densification and geodesic area '
            'QA, preserving coordinates; no GEOS global Densify repair',
        default_edge_spacing_m=2500., check_edge_spacing_m=5000.)


def prepare_canada():
    audit = equivalence_audit()
    metadata = provenance()
    report_path = HERE / 'cache/Canada/geometry_report.json'
    if report_path.exists():
        previous = json.loads(report_path.read_text())
        previous_hash = previous.get('simplification_override', {}).get(
            'helper_sha256')
        if previous_hash != geometry.file_hash(Path(canada_coverage.__file__)):
            raise ValueError('Existing Canada geometry has a different '
                             'simplification algorithm; preserve it first')
    with override_area(), override_simplification():
        report = geometry.prepare_country('Canada')
    report.update(area_qa_override=dict(metadata, equivalence_audit=audit),
        simplification_override=dict(method=canada_coverage.METHOD,
            tolerance_meaning=canada_coverage.TOLERANCE_MEANING,
            helper_sha256=geometry.file_hash(Path(canada_coverage.__file__)),
            native_symmetric_difference_fraction_tolerance=(
                geometry.SIMPLIFY_TOLERANCE),
            valid_components_holes_preserved=True))
    geometry.write_json(HERE / 'cache/Canada/geometry_report.json', report)
    geometry.write_json(HERE / 'cache/Canada/area_qa_equivalence.json',
                        dict(metadata, **audit))
    return report


if __name__ == '__main__':
    result = prepare_canada()
    print(json.dumps(dict(country='Canada', passed=result['passed'],
        cells=result['integration_cells'],
        maximum_jacobian_relative_residual=result[
            'maximum_jacobian_relative_residual'])), flush=True)
