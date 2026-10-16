"""Compare posterior means of mu and log sigma on the shared Canada mesh."""
import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / 'posterior_comparison'
os.environ.setdefault('MPLCONFIGDIR', str(OUTPUT / '.mplconfig'))
os.environ.setdefault('XDG_CACHE_HOME', str(OUTPUT / '.cache'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.tri import Triangulation
import numpy as np
import pandas as pd


def land_outlines():
    geometry = json.loads((BASE / 'design_geometry.geojson').read_text())
    rings = []
    for feature in geometry['features']:
        if feature['properties'].get('region') != 'land':
            continue
        geometry = feature['geometry']
        coordinates = geometry['coordinates']
        polygons = ([coordinates] if geometry['type'] == 'Polygon'
                    else coordinates)
        rings.extend(np.asarray(ring) / 1000
                     for polygon in polygons for ring in polygon)
    return rings


def mcmc_mean(name, samples, vertices):
    values = np.load(BASE / 'mcmc/posterior' / f'mesh_{name}.npy',
                     mmap_mode='r')
    assert values.shape == (5, samples, vertices)
    total = np.zeros(vertices)
    for chain in range(5):
        for first in range(0, samples, 250):
            block = values[chain, first:min(first + 250, samples)]
            assert np.isfinite(block).all()
            total += block.sum(axis=0)
    return total / (5 * samples)


def draw_panel(axis, triangulation, rings, values, title, norm, cmap):
    image = axis.tripcolor(triangulation, values, shading='gouraud',
                           norm=norm, cmap=cmap)
    axis.add_collection(LineCollection(rings, colors='#263442',
                                       linewidths=.4, alpha=.85))
    axis.set_aspect('equal')
    axis.set_title(title, fontsize=12, pad=9)
    axis.set_xlabel('Easting (km)', fontsize=9)
    axis.set_ylabel('Northing (km)', fontsize=9)
    axis.tick_params(labelsize=8, colors='#526474')
    axis.spines[['top', 'right']].set_visible(False)
    axis.margins(.015)
    return image


def make_figure(triangulation, rings, means, layout):
    if layout == 'combined':
        rows, columns, size = 2, 3, (18.6, 11.2)
        title = 'Canada: posterior means and their differences'
    elif layout == 'means':
        rows, columns, size = 2, 2, (12.6, 11.2)
        title = 'Canada: posterior means'
    else:
        rows, columns, size = 1, 2, (12.6, 6.2)
        title = 'Canada: posterior mean differences'

    figure, axes = plt.subplots(rows, columns, figsize=size,
                                 layout='constrained', squeeze=False)
    figure.suptitle(title, fontsize=18, weight='semibold')
    labels = dict(mu='μ', logsigma='log σ')
    units = dict(mu='cm', logsigma='log units (σ measured in cm)')
    for row, name in enumerate(['mu', 'logsigma']):
        a, b = means[name]
        difference = a - b
        shared = Normalize(vmin=min(a.min(), b.min()),
                            vmax=max(a.max(), b.max()))
        limit = max(float(np.max(abs(difference))), 1e-12)
        centered = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        if layout == 'differences':
            panels = [(difference, f'{labels[name]}: MCMC − SpatialGEV',
                       centered, 'RdBu_r')]
        else:
            panels = [(a, f'{labels[name]}: MCMC', shared, 'viridis'),
                      (b, f'{labels[name]}: SpatialGEV', shared, 'viridis')]
            if layout == 'combined':
                panels.append((difference,
                               f'{labels[name]}: MCMC − SpatialGEV',
                               centered, 'RdBu_r'))
        for column, (values, label, norm, cmap) in enumerate(panels):
            axis = (axes[0, row] if layout == 'differences'
                    else axes[row, column])
            image = draw_panel(axis, triangulation, rings, values, label,
                                norm, cmap)
            figure.colorbar(image, ax=axis, location='bottom', shrink=.88,
                            pad=.065, aspect=30, label=units[name])
    figure.savefig(OUTPUT / f'posterior_mean_{layout}.png', dpi=240,
                    facecolor='white')
    plt.close(figure)


def main():
    OUTPUT.mkdir(exist_ok=True)
    mcmc_folder = BASE / 'mcmc'
    spatial_folder = BASE / 'Canada_SpatialGEV'
    summaries = [json.loads((folder / 'summary.json').read_text())
                 for folder in [mcmc_folder, spatial_folder]]
    assert all(summary['complete'] for summary in summaries)
    metadata_path = mcmc_folder / 'posterior/metadata.json'
    metadata = json.loads(metadata_path.read_text())
    assert metadata['model_fingerprint'] == summaries[1]['model_fingerprint']
    samples = summaries[0]['samples_per_chain']
    with np.load(BASE / 'mesh.npz') as mesh:
        vertices, triangles = mesh['vertices'], mesh['triangles']
    for folder in [mcmc_folder, spatial_folder]:
        with np.load(folder / 'posterior/mesh.npz') as mesh:
            assert np.array_equal(mesh['vertices'], vertices)
            assert np.array_equal(mesh['triangles'], triangles)
    tables = [pd.read_csv(folder / 'posterior_fields.csv')
              for folder in [mcmc_folder, spatial_folder]]
    for table in tables:
        assert len(table) == len(vertices)
        assert np.allclose(table[['easting_km', 'northing_km']], vertices,
                           rtol=0, atol=1e-9)

    means, metrics = {}, {}
    comparison = pd.DataFrame(dict(vertex=np.arange(len(vertices)),
                                    easting_km=vertices[:, 0],
                                    northing_km=vertices[:, 1]))
    for name in ['mu', 'logsigma']:
        a = mcmc_mean(name, samples, len(vertices))
        assert np.allclose(a, tables[0][name + '_mean'], rtol=1e-10,
                           atol=1e-10)
        b = tables[1][name + '_mean'].to_numpy()
        assert np.isfinite(b).all()
        means[name] = a, b
        difference = a - b
        comparison[name + '_mcmc_mean'] = a
        comparison[name + '_spatialgev_mean'] = b
        comparison[name + '_difference'] = difference
        metrics[name] = dict(
            minimum_difference=float(difference.min()),
            maximum_difference=float(difference.max()),
            mean_absolute_difference=float(np.mean(abs(difference))),
            root_mean_square_difference=float(np.sqrt(np.mean(difference**2))))
    comparison.to_csv(OUTPUT / 'posterior_mean_comparison.csv', index=False)
    triangulation = Triangulation(*vertices.T, triangles)
    rings = land_outlines()
    for layout in ['combined', 'means', 'differences']:
        make_figure(triangulation, rings, means, layout)

    sources = [mcmc_folder / 'posterior_fields.csv',
               spatial_folder / 'posterior_fields.csv', BASE / 'mesh.npz',
               BASE / 'design_geometry.geojson', Path(__file__)]
    manifest = dict(
        fields=['mu', 'logsigma'], mesh_vertices=len(vertices),
        difference='MCMC minus SpatialGEV', mcmc_chains=5,
        mcmc_samples_per_chain=samples, mcmc_total_draws=5 * samples,
        mcmc_estimator='Mean over all retained mesh-field draws; no thinning.',
        spatialgev_estimator='Analytic mean of fitted joint Gaussian.',
        plotting_domain='Complete mesh including boundary buffer.',
        mean_color_scales='Shared between methods within each field.',
        difference_color_scales='Symmetric about zero; no clipping.',
        metric_scope='Unweighted mesh vertices including boundary buffer.',
        metrics=metrics,
        source_sha256={str(p.relative_to(BASE)):
                       hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sources})
    manifest_path = OUTPUT / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
