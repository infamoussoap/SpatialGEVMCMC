"""Extract and plot a small Edinburgh target from the saved UK mesh."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault('MPLCONFIGDIR',
                      str(Path(tempfile.gettempdir()) / 'lrgev-matplotlib'))

import matplotlib
matplotlib.use('Agg')
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from pyproj import Transformer
import scipy.sparse as ss
from scipy.sparse.csgraph import connected_components

plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from package.mcmc import ObservationData, TriMesh


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def extract_submesh(original, center, target):
    """Choose the radial triangle cutoff nearest a requested vertex count.

    Parameters
    ----------
    original : TriMesh
        Saved UK triangulation in EPSG:27700 kilometers.
    center : (2,) np.ndarray
        Edinburgh easting and northing in kilometers.
    target : int
        Desired number of used mesh vertices.

    Returns
    -------
    mesh : TriMesh
        Original triangles with locally remapped vertex indices.
    vertex_ids, triangle_ids : np.ndarray
        Zero-based indices into the saved UK mesh.
    radius : float
        Maximum retained triangle-centroid distance, in kilometers.
    """
    centroids = original.vertices[original.triangles].mean(axis=1)
    distances = np.linalg.norm(centroids - center, axis=1)
    order = np.argsort(distances, kind='stable')

    seen, candidates = set(), []
    for index, triangle_id in enumerate(order):
        seen.update(original.triangles[triangle_id])
        if (index + 1 < len(order)
                and distances[triangle_id] == distances[order[index + 1]]):
            continue

        candidates.append((abs(len(seen) - target), -(index + 1)))

    # Fill all triangles available at the chosen vertex count.
    _, negative_count = min(candidates)
    count = -negative_count
    triangle_ids = np.sort(order[:count])
    vertex_ids, inverse = np.unique(original.triangles[triangle_ids],
                                    return_inverse=True)
    mesh = TriMesh(original.vertices[vertex_ids], inverse.reshape(-1, 3))

    return mesh, vertex_ids, triangle_ids, float(distances[order[count - 1]])


def mesh_edges(mesh):
    triangles = mesh.triangles
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                            triangles[:, [2, 0]]))
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0,
                              return_counts=True)

    return edges, edges[counts == 1]


def subset_observations(mesh, vertex_ids):
    source = ROOT / 'mesh/UK'
    stations = pd.read_csv(source / 'stations.csv', dtype={'src_id': str})
    xy = stations[['easting_km', 'northing_km']].to_numpy()
    triangulation = mtri.Triangulation(*mesh.vertices.T, mesh.triangles)
    containing = triangulation.get_trifinder()(*xy.T)
    station_ids = np.flatnonzero(containing >= 0)
    stations = stations.iloc[station_ids].reset_index(drop=True)
    if stations.empty:
        raise ValueError('The extracted mesh contains no selected stations')

    original = ObservationData.load(source / 'data.npz')
    table_ids = pd.read_csv(source / 'stations.csv', dtype={'src_id': str})
    np.testing.assert_array_equal(original.station_ids, table_ids.src_id)
    remap = np.full(len(original.station_xy), -1, dtype=np.int64)
    remap[station_ids] = np.arange(len(station_ids))
    observation_ids = np.flatnonzero(remap[original.station_index] >= 0)
    data = ObservationData(original.values[observation_ids],
        remap[original.station_index[observation_ids]], xy[station_ids],
        stations.src_id.tolist())
    np.testing.assert_array_equal(data.counts, stations.n_observations)
    np.testing.assert_array_equal(data.counts, stations.n_years)

    annual = pd.read_csv(ROOT / 'data/clean_data/UK/annual_maxima.csv',
                         dtype={'src_id': str})
    annual = annual.loc[annual.src_id.isin(stations.src_id)]
    annual = annual.sort_values(['src_id', 'year']).reset_index(drop=True)
    np.testing.assert_array_equal(annual.annual_max_rainfall_mm, data.values)
    np.testing.assert_array_equal(annual.src_id,
        np.asarray(data.station_ids)[data.station_index])
    if annual.duplicated(['src_id', 'year']).any():
        raise ValueError('Duplicate annual station observations')
    if annual.completeness.min() < 0.7 or data.counts.min() < 10:
        raise ValueError('The active UK data-selection rules are violated')

    matrix = mesh.station_matrix(data.station_xy)
    reference = ss.load_npz(source / 'station_matrix.npz')
    reference = reference[station_ids][:, vertex_ids]
    difference = matrix - reference
    interpolation_error = (float(abs(difference.data).max())
                           if difference.nnz else 0.0)
    np.testing.assert_allclose(matrix.sum(axis=1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matrix @ mesh.vertices, data.station_xy,
                               rtol=0, atol=1e-8)
    if interpolation_error > 1e-10 or np.any(matrix.data < 0):
        raise ValueError('Station interpolation changed after truncation')

    return (stations, data, annual, matrix, station_ids, observation_ids,
            interpolation_error)


def load_land():
    geometry = json.loads(
        (ROOT / 'mesh/UK/design_geometry.geojson').read_text())
    polygons, outlines = [], []
    for feature in geometry['features']:
        if feature['properties'].get('region') != 'land':
            continue

        shape = feature['geometry']
        coordinates = shape['coordinates']
        if shape['type'] == 'Polygon':
            coordinates = [coordinates]

        for polygon in coordinates:
            polygons.append(np.asarray(polygon[0]) / 1000)
            outlines.extend(np.asarray(ring) / 1000 for ring in polygon)

    return polygons, outlines


def plot_mesh(mesh, stations, center, radius, observation_count):
    polygons, outlines = load_land()
    edges, boundary = mesh_edges(mesh)
    lower, upper = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    padding = 0.055 * (upper - lower)

    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42,
                         'axes.spines.top': False,
                         'axes.spines.right': False})
    figure, axis = plt.subplots(figsize=(10.8, 8.3))
    figure.subplots_adjust(left=0.09, right=0.74, bottom=0.12, top=0.86)
    figure.patch.set_facecolor('#ffffff')
    axis.set_facecolor('#edf5f8')
    axis.add_collection(PolyCollection(polygons, facecolor='#f5f2e9',
                                        edgecolor='none', zorder=0))
    axis.add_collection(LineCollection(outlines, colors='#9eaaab',
                                        linewidths=0.7, zorder=1))
    axis.add_collection(LineCollection(mesh.vertices[edges],
        colors='#87929c', linewidths=0.65, zorder=2))
    axis.add_collection(LineCollection(mesh.vertices[boundary],
        colors='#384956', linewidths=1.4, zorder=3))
    axis.scatter(*mesh.vertices.T, s=12, color='#384956', zorder=4)
    xy = stations[['easting_km', 'northing_km']].to_numpy()
    axis.scatter(*xy.T, s=20, color='#0079b5', edgecolors='white',
                  linewidths=0.35, zorder=5)
    axis.scatter(*center, s=165, marker='*', color='#c44235',
                  edgecolors='white', linewidths=0.65, zorder=6)
    axis.annotate('Edinburgh', center, xytext=(8, -18),
                   textcoords='offset points', color='#9e3027',
                   fontsize=12, weight='bold', zorder=7)
    axis.set(xlim=(lower[0] - padding[0], upper[0] + padding[0]),
             ylim=(lower[1] - padding[1], upper[1] + padding[1]),
             xlabel='Easting (km, British National Grid)',
             ylabel='Northing (km, British National Grid)')
    axis.set_aspect('equal')
    axis.tick_params(colors='#52616d')

    figure.suptitle('Edinburgh: a local subset of the UK mesh',
                      x=0.09, y=0.965, ha='left', fontsize=19, weight='bold')
    figure.text(0.09, 0.915,
        f'{mesh.n_vertices} vertices  |  {len(mesh.triangles)} triangles'
        f'  |  {len(stations)} stations'
        f'  |  {observation_count:,} annual maxima',
        fontsize=11, color='#52616d')

    inset = figure.add_axes([0.775, 0.52, 0.20, 0.32])
    inset.set_facecolor('#edf5f8')
    inset.add_collection(PolyCollection(polygons, facecolor='#e5e4dd',
                                         edgecolor='#9eaaab', linewidth=0.4))
    inset.add_patch(Rectangle(lower, *(upper - lower), fill=False,
                               edgecolor='#c44235', linewidth=1.4))
    inset.scatter(*center, s=18, color='#c44235', zorder=3)
    inset.set(xlim=(-100, 700), ylim=(-30, 1240), title='UK location')
    inset.set_aspect('equal')
    inset.set_xticks([])
    inset.set_yticks([])

    handles = [Line2D([], [], color='#87929c', lw=0.8,
                      label='Original UK triangles'),
               Line2D([], [], color='#384956', lw=1.4,
                      label='Truncated mesh boundary'),
               Line2D([], [], color='#384956', marker='o', ls='',
                      markersize=4, label='Mesh vertices'),
               Line2D([], [], color='#0079b5', marker='o', ls='',
                      markersize=5, label='Rainfall stations'),
               Line2D([], [], color='#c44235', marker='*', ls='',
                      markersize=10, label='Edinburgh center')]
    figure.legend(handles=handles, loc='upper left',
                    bbox_to_anchor=(0.76, 0.45), frameon=False,
                    fontsize=9, labelspacing=1.0)
    figure.text(0.775, 0.19,
        f'Centroid cutoff: {radius:.1f} km\n'
        'Original mesh geometry retained\n'
        'Coordinates: EPSG:27700\n'
        'Observations: 1996\N{EN DASH}2025',
        fontsize=9, color='#52616d', linespacing=1.7)

    for extension in ('png', 'pdf'):
        figure.savefig(HERE / f'edinburgh_mesh_stations.{extension}',
                         dpi=220, facecolor='white')

    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-vertices', type=int, default=100)
    args = parser.parse_args()
    if not 3 <= args.target_vertices <= 1337:
        parser.error('--target-vertices must be between 3 and 1337')

    source = ROOT / 'mesh/UK'
    original = TriMesh.load(source / 'mesh.npz')
    center_lonlat = [-3.1883, 55.9533]
    projection = Transformer.from_crs(4326, 27700, always_xy=True)
    center = np.asarray(projection.transform(*center_lonlat)) / 1000
    mesh, vertex_ids, triangle_ids, radius = extract_submesh(
        original, center, args.target_vertices)
    result = subset_observations(mesh, vertex_ids)
    (stations, data, annual, matrix, station_ids, observation_ids,
     error) = result

    edges, boundary = mesh_edges(mesh)
    graph = ss.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                          shape=(mesh.n_vertices, mesh.n_vertices))
    components = connected_components(graph, directed=False)[0]
    if components != 1:
        raise ValueError('The extracted mesh is disconnected')

    np.testing.assert_array_equal(mesh.vertices, original.vertices[vertex_ids])
    np.testing.assert_array_equal(vertex_ids[mesh.triangles],
                                   original.triangles[triangle_ids])
    settings_path = ROOT / 'package/_shared/configurations/UK_mcmc.json'
    settings = json.loads(settings_path.read_text())
    configuration = dict(model=settings['model'], xi=settings['xi'], seed=0)

    mesh.save(HERE / 'mesh.npz')
    stations.to_csv(HERE / 'stations.csv', index=False)
    annual.to_csv(HERE / 'annual_maxima.csv', index=False)
    ss.save_npz(HERE / 'station_matrix.npz', matrix)
    np.savez_compressed(HERE / 'data.npz', values=data.values,
        station_index=data.station_index, station_xy=data.station_xy,
        station_ids=np.asarray(data.station_ids))
    np.savez_compressed(HERE / 'original_mesh_indices.npz',
        vertices=vertex_ids, triangles=triangle_ids, stations=station_ids,
        observations=observation_ids)
    write_json(HERE / 'configuration.json', configuration)

    sources = [source / name for name in (
        'mesh.npz', 'stations.csv', 'station_matrix.npz', 'data.npz',
        'data_audit.json', 'design_geometry.geojson')]
    sources += [ROOT / 'data/clean_data/UK/annual_maxima.csv', settings_path]
    metadata = dict(
        purpose='Local UK target for a future rstan-NUTS comparison',
        preparation_only=True, sampling_performed=False,
        selection=('Whole original UK triangles with centroids within the '
                   'radial cutoff; closest vertex count to target, then '
                   'largest triangle count. Stations inside their union.'),
        target_vertices=args.target_vertices, mesh_vertices=mesh.n_vertices,
        mesh_triangles=len(mesh.triangles), centroid_cutoff_km=radius,
        center_longitude_latitude=center_lonlat,
        center_easting_northing_km=center.tolist(), crs='EPSG:27700',
        coordinate_units='km', response_units='mm',
        mesh_bounds_km=[mesh.vertices.min(axis=0).tolist(),
                        mesh.vertices.max(axis=0).tolist()],
        boundary_condition='Natural Neumann after FEM reassembly',
        target_scope=('A different finite-domain target from the full UK '
                      'posterior; no exterior observations are retained.'),
        prior_note=('UK priors and fixed offsets are preserved. The 300 km '
                    'range thresholds can produce appreciable boundary '
                    'effects on the localized domain.'),
        input_selection=json.loads((source / 'data_audit.json').read_text()),
        observations=data.audit(),
        first_year=int(annual.year.min()), last_year=int(annual.year.max()),
        validation=dict(connected_components=int(components),
            euler_characteristic=mesh.n_vertices - len(edges)
                                 + len(mesh.triangles),
            boundary_edges=len(boundary), original_coordinates_unchanged=True,
            original_connectivity_unchanged=True, all_stations_contained=True,
            maximum_interpolation_weight_change=error,
            minimum_annual_coverage=float(annual.completeness.min())),
        source_sha256={str(path.relative_to(ROOT)): file_hash(path)
                       for path in sources})
    write_json(HERE / 'metadata.json', metadata)
    plot_mesh(mesh, stations, center, radius, len(data.values))

    print(json.dumps(dict(vertices=mesh.n_vertices,
        triangles=len(mesh.triangles), stations=len(stations),
        observations=len(data.values), centroid_cutoff_km=radius,
        plot=str(HERE / 'edinburgh_mesh_stations.png')), indent=2))


if __name__ == '__main__':
    main()
