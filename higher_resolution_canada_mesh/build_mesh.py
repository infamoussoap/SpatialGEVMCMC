"""Build and validate a Canada mesh with twice the nodal density."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys

OUTPUT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(OUTPUT / '.mplconfig'))
os.environ.setdefault('XDG_CACHE_HOME', str(OUTPUT / '.cache'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pyproj import Transformer
import scipy.sparse as ss
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay
import shapely
from shapely.ops import polygonize

ROOT = OUTPUT.parent
SOURCE = ROOT / 'Experiments/finalized_meshes/Canada'
sys.path.insert(0, str(ROOT / 'Experiments/vendor'))

from lrsol_asis_gev.mesh import TriMesh
from lrsol_asis_gev.spde import assemble_fem


def mesh_edges(triangles):
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                            triangles[:, [2, 0]]))
    return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)


def build_mesh(source, spacing):
    edges, counts = mesh_edges(source.triangles)
    lines = shapely.linestrings(source.vertices[edges[counts == 1]])
    domains = list(polygonize(lines))
    assert len(domains) == 1 and not domains[0].interiors
    domain = domains[0]

    # Retain every boundary corner and subdivide its straight segments.
    ring = np.asarray(domain.exterior.coords)
    boundary = []
    for a, b in zip(ring[:-1], ring[1:]):
        n = int(np.ceil(np.linalg.norm(b - a) / spacing))
        boundary.extend(a + (b - a) * np.arange(n)[:, None] / n)
    boundary = np.asarray(boundary)

    lower = source.vertices.min(axis=0)
    upper = source.vertices.max(axis=0)
    rows = []
    for j, y in enumerate(np.arange(lower[1], upper[1],
                                    spacing * np.sqrt(3) / 2)):
        x = np.arange(lower[0], upper[0], spacing) + (j % 2) * spacing / 2
        rows.append(np.column_stack((x, np.full(len(x), y))))
    interior = np.concatenate(rows)
    points = shapely.points(interior)
    keep = (shapely.contains(domain, points)
            & (shapely.distance(domain.boundary, points) >= .52 * spacing))
    vertices = np.concatenate((boundary, interior[keep]))

    triangles = Delaunay(vertices).simplices
    polygons = shapely.polygons(vertices[triangles])
    # Qhull can emit zero-area simplices along subdivided boundary segments.
    keep = (shapely.covers(domain.buffer(1e-8), polygons)
            & (shapely.area(polygons) > 1e-6))
    mesh = TriMesh(vertices, triangles[keep])

    edges, counts = mesh_edges(mesh.triangles)
    expected = {tuple(sorted((i, (i + 1) % len(boundary))))
                for i in range(len(boundary))}
    assert set(map(tuple, edges[counts == 1])) == expected
    return mesh, domain


def validate_mesh(mesh, domain, station_xy, A, mass, G):
    vertices, triangles = mesh.vertices, mesh.triangles
    edges, counts = mesh_edges(triangles)
    lengths = np.linalg.norm(np.diff(vertices[edges], axis=1)[:, 0], axis=1)
    p = vertices[triangles]
    sides = np.linalg.norm(p[:, [1, 2, 0]] - p[:, [2, 0, 1]], axis=2)
    angles = []
    for j in range(3):
        a, b, c = np.roll(sides, j, axis=1).T
        cosine = (b * b + c * c - a * a) / (2 * b * c)
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))

    polygons = shapely.polygons(p)
    union = shapely.union_all(polygons)
    domain_error = union.symmetric_difference(domain).area
    overlap_error = abs(shapely.area(polygons).sum() - union.area)
    unity_error = float(np.max(abs(np.asarray(A.sum(axis=1)).ravel() - 1)))
    linear_error = float(np.max(abs(A @ vertices - station_xy)))
    null_error = float(np.max(abs(G @ np.ones(mesh.n_vertices))))
    components = connected_components(G, directed=False, return_labels=False)
    holes = 1 - (len(vertices) - len(edges) + len(triangles))

    assert domain_error < 1e-6 and overlap_error < 1e-6
    assert min(map(np.min, angles)) >= 20
    assert unity_error < 1e-12 and linear_error < 1e-8
    assert null_error < 1e-10 and np.all(mass > 0)
    assert components == 1 and holes == 0 and np.all(counts <= 2)
    assert abs(mass.sum() - domain.area) < 1e-6
    assert A.data.min() >= 0

    solve_checks = []
    rhs = np.random.default_rng(20261016).normal(size=mesh.n_vertices)
    for rho in [139, 165, 328, 600]:
        kappa = np.sqrt(8) / rho
        K = kappa * kappa * ss.diags(mass) + G
        Q = K @ ss.diags(1 / mass) @ K
        solution = spsolve(Q.tocsc(), rhs)
        error = float(np.linalg.norm(Q @ solution - rhs)
                      / np.linalg.norm(rhs))
        assert error < 1e-8
        solve_checks.append(dict(range_km=rho, relative_solve_error=error))

    return dict(vertices=mesh.n_vertices, triangles=len(triangles),
                coefficients_per_field=mesh.n_vertices,
                field_coefficients=2 * mesh.n_vertices,
                free_parameters_per_chain=2 * mesh.n_vertices + 5,
                stations=len(station_xy), stations_inside=len(station_xy),
                unique_edges=len(edges), boundary_edges=int(sum(counts == 1)),
                minimum_edge_km=float(lengths.min()),
                median_edge_km=float(np.median(lengths)),
                maximum_edge_km=float(lengths.max()),
                minimum_angle_deg=float(np.min(angles)),
                domain_symmetric_difference_km2=float(domain_error),
                triangle_overlap_error_km2=float(overlap_error),
                partition_of_unity_error=unity_error,
                linear_interpolation_error_km=linear_error,
                stiffness_constant_null_error=null_error,
                connected_components=int(components), holes=int(holes),
                fem_sparse_solve_checks=solve_checks)


def plot_mesh(mesh, stations, geometry, spacing):
    fig, axis = plt.subplots(figsize=(12, 10.5))
    fig.subplots_adjust(left=.09, right=.98, bottom=.08, top=.89)
    fig.text(.09, .96, 'Canada: higher-resolution mesh', fontsize=23,
             weight='bold', ha='left')
    subtitle = (f'{mesh.n_vertices:,} coefficients per field  |  '
                f'{len(mesh.triangles):,} triangles  |  '
                f'{len(stations):,} stations\n'
                f'{spacing:.1f} km lattice spacing  |  EPSG:3347')
    fig.text(.09, .908, subtitle, fontsize=11, color='#536d82', ha='left',
             linespacing=1.6)
    v = mesh.vertices
    axis.triplot(v[:, 0], v[:, 1], mesh.triangles, color='#a6b7c8',
                 linewidth=.32, zorder=1)
    for feature in geometry['features']:
        coordinates = feature['geometry']['coordinates']
        polygons = ([coordinates]
                    if feature['geometry']['type'] == 'Polygon'
                    else coordinates)
        land = feature['properties']['region'] == 'land'
        for polygon in polygons:
            for ring in polygon:
                xy = np.asarray(ring) / 1000
                axis.plot(xy[:, 0], xy[:, 1],
                          color='#3c4c5a' if land else '#617d94',
                          linewidth=.6 if land else .9, zorder=2)
    axis.scatter(stations['easting_km'], stations['northing_km'], s=6,
                 color='#df4938', alpha=.75, edgecolors='white',
                 linewidths=.12, zorder=3)
    handles = [Line2D([], [], color='#a6b7c8', linewidth=.8, label='Mesh'),
               Line2D([], [], color='#3c4c5a', linewidth=.8,
                      label='Canada outline'),
               Line2D([], [], color='#df4938', marker='o', linestyle='',
                      markersize=5, label='Observation stations')]
    axis.legend(handles=handles, loc='lower left', framealpha=.96,
                edgecolor='#e1e7ed', fontsize=10)
    axis.set_aspect('equal')
    axis.set_xlabel('Easting (km)', fontsize=11)
    axis.set_ylabel('Northing (km)', fontsize=11)
    axis.tick_params(colors='#536d82')
    axis.spines[['top', 'right']].set_visible(False)
    axis.margins(.025)
    for extension in ['png', 'svg']:
        fig.savefig(OUTPUT / f'mesh_stations.{extension}', dpi=200,
                    facecolor='white')
    plt.close(fig)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = TriMesh.load(SOURCE / 'mesh.npz')
    spacing = 110 / np.sqrt(2)
    mesh, domain = build_mesh(source, spacing)
    with np.load(SOURCE / 'data.npz', allow_pickle=False) as data:
        station_xy = data['station_xy']
    A = mesh.station_matrix(station_xy)
    mass, G = assemble_fem(mesh)
    validation = validate_mesh(mesh, domain, station_xy, A, mass, G)

    mesh.save(OUTPUT / 'mesh.npz')
    np.save(OUTPUT / 'vertices.npy', mesh.vertices)
    np.save(OUTPUT / 'triangles.npy', mesh.triangles)
    np.save(OUTPUT / 'lumped_mass.npy', mass)
    ss.save_npz(OUTPUT / 'stiffness.npz', G)
    ss.save_npz(OUTPUT / 'station_matrix.npz', A)
    transform = Transformer.from_crs('EPSG:3347', 'EPSG:4326', always_xy=True)
    lon, lat = transform.transform(*(mesh.vertices * 1000).T)
    vertices = pd.DataFrame(dict(easting_km=mesh.vertices[:, 0],
                                 northing_km=mesh.vertices[:, 1],
                                 longitude=lon, latitude=lat))
    vertices.to_csv(OUTPUT / 'vertices.csv', index=False)

    copied = ['data.npz', 'stations.csv', 'data_audit.json',
              'design_geometry.geojson']
    for name in copied:
        shutil.copyfile(SOURCE / name, OUTPUT / name)
        assert file_hash(SOURCE / name) == file_hash(OUTPUT / name)
    stations = pd.read_csv(OUTPUT / 'stations.csv')
    assert np.allclose(stations[['easting_km', 'northing_km']], station_xy)
    geometry = json.loads((OUTPUT / 'design_geometry.geojson').read_text())
    plot_mesh(mesh, stations, geometry, spacing)

    metadata = dict(complete=True, sampling_run=False,
                    mesh_type='single_fixed_P1_FEM_mesh', units='km',
                    projected_crs='EPSG:3347',
                    source_mesh='Experiments/finalized_meshes/Canada/mesh.npz',
                    design=dict(lattice_spacing_km=spacing,
                                target_nodal_density_ratio=2,
                                boundary_clearance_spacing_ratio=.52,
                                outer_boundary_unchanged=True,
                                minimum_accepted_angle_deg=20),
                    previous_coefficients_per_field=source.n_vertices,
                    actual_nodal_density_ratio=(mesh.n_vertices
                                               / source.n_vertices),
                    data_unchanged=True, validation=validation)
    metadata_path = OUTPUT / 'metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    names = ['mesh.npz', 'vertices.npy', 'triangles.npy', 'vertices.csv',
             'lumped_mass.npy', 'stiffness.npz', 'station_matrix.npz',
             'mesh_stations.png', 'mesh_stations.svg', 'metadata.json',
             'build_mesh.py', 'README.md'] + copied
    manifest = dict(source_directory='Experiments/finalized_meshes/Canada',
                    source_mesh_sha256=file_hash(SOURCE / 'mesh.npz'),
                    output_sha256={name: file_hash(OUTPUT / name)
                                   for name in names},
                    unchanged_source_sha256={name: file_hash(SOURCE / name)
                                             for name in copied})
    manifest_path = OUTPUT / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
