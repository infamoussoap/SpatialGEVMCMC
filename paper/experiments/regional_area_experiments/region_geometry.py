"""Clip administrative land polygons to fitted meshes for area inference."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from pyproj import CRS, Proj, Transformer
import shapely
from shapely.affinity import scale
from shapely.geometry import shape
from shapely.ops import transform
from shapely.strtree import STRtree


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COUNTRIES = {'UK': 27700, 'France': 2154, 'Canada': 3347}
SIMPLIFY_METERS = {'UK': 50., 'France': 50., 'Canada': 100.}
SIMPLIFY_TOLERANCE = 1e-4
JACOBIAN_TOLERANCE = 1e-5
MIDPOINTS = np.array([[.5, .5, 0.], [0., .5, .5], [.5, 0., .5],
                     [1 / 3, 1 / 3, 1 / 3]])


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry] if geometry.area > 0 else []
    if hasattr(geometry, 'geoms'):
        return [part for item in geometry.geoms
                for part in polygon_parts(item)]
    return []


def topology_counts(geometry):
    parts = polygon_parts(geometry)
    return len(parts), sum(len(part.interiors) for part in parts)


def comparison_area(first, second):
    try:
        return first.symmetric_difference(second).area, 0., 0.
    except shapely.errors.GEOSException:
        pass

    for grid in [1e-6, 1e-5, 1e-4, .001, .01]:
        try:
            difference = shapely.symmetric_difference(
                first, second, grid_size=grid).area
        except shapely.errors.GEOSException:
            continue

        error = 2 * np.sqrt(2) * grid * (first.length + second.length)
        error += 100 * grid**2 * sum(topology_counts(first))
        return difference, grid, error

    raise ValueError('Cannot measure simplification symmetric difference')


def simplify_region(geometry, initial_m):
    if not geometry.is_valid:
        raise ValueError('Boundary source geometry is invalid')
    original_counts = topology_counts(geometry)
    history = []
    tolerance = initial_m

    for _ in range(15):
        candidate = geometry.simplify(tolerance, preserve_topology=True)
        if not candidate.is_valid:
            history.append(dict(tolerance_m=tolerance, accepted=False,
                reason='Simplifier returned invalid output'))
            tolerance /= 2
            continue

        try:
            difference, comparison_grid, error = comparison_area(
                geometry, candidate)
        except ValueError:
            history.append(dict(tolerance_m=tolerance, accepted=False,
                reason='Symmetric-difference area comparison failed'))
            tolerance /= 2
            continue

        fraction = (difference + error) / geometry.area
        unchanged_topology = topology_counts(candidate) == original_counts
        history.append(dict(tolerance_m=tolerance,
            symmetric_difference_fraction=float(fraction),
            comparison_precision_grid_m=comparison_grid,
            comparison_rounding_area_allowance_m2=float(error),
            topology_preserved=unchanged_topology))
        if (candidate.is_valid and unchanged_topology
                and fraction <= SIMPLIFY_TOLERANCE):
            return candidate, history
        tolerance /= 2

    history.append(dict(tolerance_m=0., symmetric_difference_fraction=0.,
                        topology_preserved=True))
    return geometry, history


class AreaProjection:
    """Evaluate native-ellipsoid physical area and inverse area scale."""

    def __init__(self, epsg):
        self.crs = CRS.from_epsg(epsg)
        self.projection = Proj(self.crs)
        self.inverse = Transformer.from_crs(
            self.crs, self.crs.geodetic_crs, always_xy=True)
        self.to_wgs84 = Transformer.from_crs(
            self.crs, CRS.from_epsg(4326), always_xy=True)
        self.geod = self.crs.get_geod()

    def jacobian(self, xy_km):
        shape_before = xy_km.shape[:-1]
        points = np.asarray(xy_km).reshape(-1, 2) * 1000
        lon, lat = self.inverse.transform(points[:, 0], points[:, 1])
        factors = self.projection.get_factors(lon, lat)
        value = 1 / np.asarray(factors.areal_scale)
        if not np.isfinite(value).all() or np.any(value <= 0):
            raise ValueError('Invalid inverse projection area factor')
        return value.reshape(shape_before)

    def area(self, geometry_m, segment_m=2500.):
        if geometry_m.is_empty:
            return 0.
        dense = shapely.segmentize(geometry_m, segment_m)
        geographic = transform(self.inverse.transform, dense)
        geographic = shapely.orient_polygons(geographic, exterior_cw=False)
        area, _ = self.geod.geometry_area_perimeter(geographic)
        return abs(float(area)) / 1e6


def native_area(vertices):
    a = vertices[:, 1] - vertices[:, 0]
    b = vertices[:, 2] - vertices[:, 0]
    return abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


def split_triangles(vertices):
    a, b, c = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    children = np.stack((np.stack((a, ab, ca), axis=1),
                         np.stack((ab, b, bc), axis=1),
                         np.stack((ca, bc, c), axis=1),
                         np.stack((ab, bc, ca), axis=1)), axis=1)
    return children.reshape(-1, 3, 2)


def refine_jacobian(vertices, parents, regions, projection):
    complete, parent_parts, region_parts, level_parts = [], [], [], []
    residual_parts, history = [], []
    level = 0

    while len(vertices):
        jacobian = projection.jacobian(vertices)
        points = np.einsum('qv,nvd->nqd', MIDPOINTS, vertices)
        actual = projection.jacobian(points)
        interpolated = jacobian @ MIDPOINTS.T
        residual = np.max(abs(interpolated / actual - 1), axis=1)
        good = residual <= JACOBIAN_TOLERANCE
        history.append(dict(level=level, considered=len(vertices),
            accepted=int(good.sum()), refined=int((~good).sum()),
            maximum_relative_residual=float(residual.max())))
        print('Jacobian refinement', history[-1], flush=True)

        if np.any(good):
            complete.append(vertices[good])
            parent_parts.append(parents[good])
            region_parts.append(regions[good])
            level_parts.append(np.full(good.sum(), level, dtype=np.int32))
            residual_parts.append(residual[good])

        if good.all():
            break
        if level >= 12:
            raise ValueError('Inverse-Jacobian interpolation did not converge')

        vertices = split_triangles(vertices[~good])
        parents = np.repeat(parents[~good], 4)
        regions = np.repeat(regions[~good], 4)
        level += 1

    return (np.concatenate(complete), np.concatenate(parent_parts),
            np.concatenate(region_parts), np.concatenate(level_parts),
            np.concatenate(residual_parts), history)


def clip_region(region, region_number, triangles, tree):
    candidates = tree.query(region, predicate='intersects')
    vertices, parent_ids = [], []
    source_area, triangle_area = 0., 0.
    polygon_count = 0

    for parent in candidates:
        intersection = region.intersection(triangles[parent])
        for piece in polygon_parts(intersection):
            source_area += piece.area
            polygon_count += 1
            result = shapely.constrained_delaunay_triangles(piece)
            pieces = polygon_parts(result)
            produced_area = sum(item.area for item in pieces)
            if not np.isclose(produced_area, piece.area,
                              rtol=2e-8, atol=1e-18):
                raise ValueError('Constrained triangulation changed area')
            if not pieces:
                raise ValueError('Positive polygon has no triangles')

            for triangle in pieces:
                coordinates = np.asarray(triangle.exterior.coords)
                if coordinates.shape != (4, 2):
                    raise ValueError('Constrained output is not a triangle')
                if triangle.area <= 0:
                    raise ValueError('Constrained output has nonpositive area')
                vertices.append(coordinates[:3])
                parent_ids.append(parent)
                triangle_area += triangle.area

    if not vertices:
        raise ValueError('Region does not overlap the fitted mesh')
    vertices = np.asarray(vertices)
    parent_ids = np.asarray(parent_ids, dtype=np.int32)
    region_ids = np.full(len(vertices), region_number, dtype=np.int32)
    report = dict(candidates=len(candidates), clipped_polygons=polygon_count,
        integration_triangles=len(vertices),
        clipped_native_area_km2=source_area,
        triangulated_native_area_km2=triangle_area,
        relative_triangulation_area_error=abs(triangle_area / source_area - 1))
    return vertices, parent_ids, region_ids, report


def prepare_country(country):
    started = time.perf_counter()
    output = HERE / 'cache' / country
    output.mkdir(parents=True, exist_ok=True)
    boundary_path = HERE / 'boundaries' / f'{country}_regions.geojson'
    mesh_path = ROOT / 'mesh' / country / 'mesh.npz'
    source_hashes = dict(boundary=file_hash(boundary_path),
                        mesh=file_hash(mesh_path),
                        generator=file_hash(Path(__file__)))
    report_path = output / 'geometry_report.json'
    array_path = output / 'integration_geometry.npz'
    if report_path.exists() and array_path.exists():
        previous = json.loads(report_path.read_text())
        if previous.get('passed') and previous.get('source_hashes') == (
                source_hashes):
            print(country, 'using verified geometry cache', flush=True)
            return previous

    payload = json.loads(boundary_path.read_text())
    expected_crs = CRS.from_epsg(COUNTRIES[country])
    actual_crs = payload.get('crs', {}).get('properties', {}).get('name')
    if (actual_crs is not None
            and CRS.from_user_input(actual_crs) != expected_crs):
        raise ValueError('Region CRS differs from the fitted mesh projection')
    projection = AreaProjection(COUNTRIES[country])
    features = payload['features']
    region_records, cell_parts, parent_parts, index_parts = [], [], [], []

    with np.load(mesh_path, allow_pickle=False) as mesh:
        mesh_vertices = np.array(mesh['vertices'])
        mesh_indices = np.array(mesh['triangles'], dtype=np.int64)
    mesh_coordinates = mesh_vertices[mesh_indices]
    triangles = shapely.polygons(mesh_coordinates)
    tree = STRtree(triangles)
    mesh_union = shapely.union_all(triangles)

    for index, feature in enumerate(features):
        properties = feature['properties']
        region_id = properties['region_id']
        if properties.get('country', country) != country:
            raise ValueError('Region country does not match requested dataset')
        original = shape(feature['geometry'])
        simplified, history = simplify_region(
            original, SIMPLIFY_METERS[country])
        simplified_km = scale(
            simplified, xfact=.001, yfact=.001, origin=(0, 0))
        covered = simplified_km.intersection(mesh_union)
        area_original = projection.area(original)
        area_simplified = projection.area(simplified)
        covered_m = scale(covered, xfact=1000, yfact=1000, origin=(0, 0))
        covered_area = projection.area(covered_m)
        coarse_geod = projection.area(covered_m, segment_m=5000.)
        coverage = covered_area / area_simplified

        vertices, parents, regions, clipping = clip_region(
            simplified_km, index, triangles, tree)
        cell_parts.append(vertices)
        parent_parts.append(parents)
        index_parts.append(regions)
        record = dict(index=index, region_id=region_id,
            region=properties['region'], country=country,
            source_properties=properties,
            original_native_area_km2=original.area / 1e6,
            original_physical_area_km2=area_original,
            simplified_native_area_km2=simplified.area / 1e6,
            simplified_geodesic_area_km2=area_simplified,
            covered_geodesic_area_km2=covered_area,
            covered_fraction=coverage,
            missing_geodesic_area_km2=max(0., area_simplified - covered_area),
            simplification=history, clipping=clipping,
            topology=dict(original=topology_counts(original),
                          simplified=topology_counts(simplified)),
            geodesic_edge_refinement_relative_difference=abs(
                covered_area / coarse_geod - 1))
        region_records.append(record)
        print(country, region_id, 'clipped', clipping, flush=True)

    vertices = np.concatenate(cell_parts)
    parents = np.concatenate(parent_parts)
    indices = np.concatenate(index_parts)
    (vertices, parents, indices, levels, residuals,
     refinement) = refine_jacobian(vertices, parents, indices, projection)
    order = np.lexsort((parents, indices))
    vertices = vertices[order]
    parents, indices = parents[order], indices[order]
    levels, residuals = levels[order], residuals[order]
    jacobian = projection.jacobian(vertices)
    areas = native_area(vertices)
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError('Integration cells have nonpositive native area')

    origins = mesh_coordinates[parents, 0]
    matrix = np.stack((mesh_coordinates[parents, 1] - origins,
                       mesh_coordinates[parents, 2] - origins), axis=-1)
    uv = np.einsum('nij,nvj->nvi', np.linalg.inv(matrix),
                   vertices - origins[:, None])
    barycentric = np.concatenate(
        (1 - uv.sum(axis=2, keepdims=True), uv), axis=2)
    if barycentric.min() < -1e-8 or barycentric.max() > 1 + 1e-8:
        raise ValueError('Clipped integration vertex lies outside parent cell')
    np.testing.assert_allclose(barycentric.sum(axis=2), 1, atol=2e-15)
    reconstructed = np.einsum('nvi,nid->nvd', barycentric,
                               mesh_coordinates[parents])
    reconstruction_error = float(abs(reconstructed - vertices).max())
    if reconstruction_error > 1e-8:
        raise ValueError('Parent-triangle interpolation changed coordinates')

    physical_cells = areas * jacobian.mean(axis=1)
    regional_area = np.bincount(indices, weights=physical_cells,
                                minlength=len(features))
    native_weight = areas / regional_area[indices]
    normalized = np.bincount(indices,
        weights=native_weight * jacobian.mean(axis=1), minlength=len(features))
    np.testing.assert_allclose(normalized, 1, atol=5e-13)

    for index, record in enumerate(region_records):
        selected = indices == index
        record.update(cells=int(selected.sum()),
            physical_area_km2=float(regional_area[index]),
            native_area_km2=float(areas[selected].sum()),
            maximum_jacobian_relative_residual=float(
                residuals[selected].max()),
            maximum_jacobian_refinement_level=int(levels[selected].max()),
            affine_area_geodesic_relative_error=float(abs(
                regional_area[index]
                / record['covered_geodesic_area_km2'] - 1)))
        if record['affine_area_geodesic_relative_error'] > 5e-5:
            raise ValueError('Affine projection-area approximation failed')
        target_native = record['clipping']['clipped_native_area_km2']
        if not np.isclose(record['native_area_km2'], target_native,
                          rtol=1e-9, atol=1e-10):
            raise ValueError('Jacobian refinement changed native region area')

    if file_hash(boundary_path) != source_hashes['boundary']:
        raise ValueError('Boundary changed during geometry construction')
    temporary = output / 'integration_geometry.npz.tmp'
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, vertex_ids=mesh_indices[parents],
            barycentric=barycentric, jacobian=jacobian,
            native_weight=native_weight, region_index=indices,
            parent_triangle_index=parents, native_area_km2=areas,
            jacobian_refinement_level=levels,
            jacobian_relative_residual=residuals)
    temporary.replace(array_path)
    write_json(output / 'regions.json', region_records)
    report = dict(country=country, passed=True,
        prepared_utc=datetime.now(timezone.utc).isoformat(),
        source_hashes=source_hashes, crs=expected_crs.to_string(),
        coordinates='km, in the fixed fitted mesh projection',
        area_measure='Native projection ellipsoid with inverse areal scale',
        ellipsoid=expected_crs.ellipsoid.name,
        region_order=[item['region_id'] for item in region_records],
        integration_cells=len(vertices), mesh_vertices=len(mesh_vertices),
        mesh_triangles=len(mesh_indices),
        barycentric_coordinate_reconstruction_maximum_km=reconstruction_error,
        barycentric_minimum=float(barycentric.min()),
        jacobian_refinement=refinement,
        maximum_jacobian_relative_residual=float(residuals.max()),
        jacobian_residual_tolerance=JACOBIAN_TOLERANCE,
        jacobian_residual_check='Three edge midpoints and centroid; empirical '
                                'interpolation residual, not a uniform proof',
        simplification_symmetric_difference_tolerance=SIMPLIFY_TOLERANCE,
        drops_positive_polygon_components=False,
        regions=region_records, arrays_sha256=file_hash(array_path),
        elapsed_s=time.perf_counter() - started)
    write_json(report_path, report)
    print(country, 'geometry ready:', len(vertices), 'cells;',
          'max J residual', float(residuals.max()), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('country', choices=list(COUNTRIES))
    args = parser.parse_args()
    prepare_country(args.country)


if __name__ == '__main__':
    main()
