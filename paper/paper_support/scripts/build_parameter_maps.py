"""Plot national GEV parameter means and approximation-minus-MCMC maps."""
import json
import mmap
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import binary_dilation, binary_fill_holes
from scipy.special import roots_hermitenorm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from package._shared.targets import load_saved_fit

OUTPUT = ROOT / 'paper_support/fresh_run_assets/figures'
FULL = ROOT / 'experiments/regional_full_partitions'
DETAILED = ROOT / 'experiments/regional_area_experiments/boundaries'
BOUNDARIES = {
    'UK': DETAILED / 'UK_regions.geojson',
    'France': FULL / 'boundaries/France_all_regions.geojson',
    'Canada': FULL / 'refinement/boundaries/Canada_all_regions.geojson'}
TITLES = {'UK': 'UK rainfall', 'France': 'French temperature',
          'Canada': 'Canadian snowfall'}
UNITS = {'UK': 'mm', 'France': r'$^\circ\mathrm{C}$', 'Canada': 'cm'}
MEAN_LEVELS = {
    'UK': ([20, 26, 30, 34, 38, 45, 55, 70, 90],
           [5, 7, 8, 9, 10, 12, 15, 20, 32]),
    'France': ([14, 24, 29, 32, 34, 35, 36, 38, 44],
               [1.3, 1.7, 1.95, 2.15, 2.35, 2.6, 3, 4.5, 9]),
    'Canada': ([0, 20, 30, 36, 44, 55, 70, 100, 150],
               [6, 10, 14, 18, 22, 27, 35, 55, 130])}
DIFF_LEVELS = {
    'UK': ([.01, .035, .1, .25, .6], [.015, .05, .12, .28, .6]),
    'France': ([.005, .015, .035, .08, .21], [.003, .01, .03, .06, .11]),
    'Canada': ([.05, .15, .35, .9, 3.3], [.06, .2, .55, 1.3, 4.3])}
plt.rcParams['text.usetex'] = True
plt.rcParams.update({'font.family': 'serif', 'axes.titlesize': 11,
                     'axes.labelsize': 11, 'xtick.labelsize': 8})


def land_grid(country, resolution=480):
    polygons = []
    decoder = json.JSONDecoder()
    pattern = rb'\{\s*"type"\s*:\s*"Feature"\s*,'

    with BOUNDARIES[country].open('rb') as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            starts = [hit.start() for hit in re.finditer(pattern, raw)]
            assert len(starts) == {'UK': 4, 'France': 13, 'Canada': 6}[country]

            for start, end in zip(starts, starts[1:] + [len(raw)]):
                feature, _ = decoder.raw_decode(raw[start:end].decode())
                geometry = feature['geometry']
                coords = geometry['coordinates']
                if geometry['type'] == 'Polygon':
                    coords = [coords]
                else:
                    assert geometry['type'] == 'MultiPolygon'

                for rings in coords:
                    arrays = [np.asarray(r)[:, :2] / 1000 for r in rings]
                    bbox = arrays[0].min(axis=0), arrays[0].max(axis=0)
                    polygons.append((bbox, arrays))
                del feature, geometry, coords

    low = np.min([p[0][0] for p in polygons], axis=0)
    high = np.max([p[0][1] for p in polygons], axis=0)
    step = max(high - low) / resolution
    low -= step * 10
    nx, ny = np.ceil((high - low) / step + 10).astype(int)
    high = low + [nx * step, ny * step]
    extent = np.array([low[0], high[0], low[1], high[1]])

    # Draw large polygons first so that islands inside lake holes survive.
    polygons.sort(key=lambda p: np.prod(p[0][1] - p[0][0]), reverse=True)
    zoom = 3
    mask = Image.new('L', (nx * zoom, ny * zoom))
    painter = ImageDraw.Draw(mask)
    for _, rings in polygons:
        for index, ring in enumerate(rings):
            points = np.rint((ring - low) * (zoom / step) - .5).astype(int)
            points = points[np.any(points != np.roll(points, 1, axis=0), 1)]
            if len(points) >= 3:
                painter.polygon(list(map(tuple, points)),
                                fill=255 if index == 0 else 0)

    alpha = np.asarray(mask)
    visible = alpha.reshape(ny, zoom, nx, zoom).max(axis=(1, 3)) > 0
    yy, xx = np.where(binary_dilation(visible, iterations=2))
    xy = low + step * (np.column_stack((xx, yy)) + .5)
    return extent, alpha, visible, yy, xx, xy


def interpolation(mesh, xy):
    grid = mtri.Triangulation(*mesh.vertices.T, triangles=mesh.triangles)
    cells = grid.get_trifinder()(*xy.T)
    valid = cells >= 0
    ids = mesh.triangles[cells[valid]]
    verts = mesh.vertices[ids]
    matrix = (verts[:, 1:] - verts[:, :1]).transpose(0, 2, 1)
    offset = xy[valid] - verts[:, 0]
    uv = np.linalg.solve(matrix, offset[:, :, None])[:, :, 0]
    w = np.column_stack((1 - uv.sum(axis=1), uv))

    np.testing.assert_allclose(np.einsum('pi,pij->pj', w, verts),
                               xy[valid], atol=1e-9, rtol=0)
    assert w.min() > -1e-8
    return ids, w, valid


@njit(parallel=True)
def scale_sums(eta, ids, weights):
    sums = np.empty(len(ids))
    for i in prange(len(ids)):
        a, b, c = ids[i]
        u, v, w = weights[i]
        total = 0.
        for j in range(eta.shape[1]):
            total += np.exp(u * eta[a, j] + v * eta[b, j] + w * eta[c, j])
        sums[i] = total
    return sums


def gaussian_means(fit, shift, ids, w):
    n = fit.model.n
    offsets = fit.model.source.intercepts
    mu, eta = fit.field_mean.reshape(2, n)
    mu = offsets[0] + (w * mu[ids]).sum(axis=1)
    eta = offsets[1] + (w * eta[ids]).sum(axis=1)

    # Only the three vertices of one P1 cell enter each prediction.
    cov = fit.field_factor.entries(ids[:, :, None] + n, ids[:, None, :] + n)
    var = np.einsum('pi,pij,pj->p', w, cov, w)
    slope = np.einsum('pi,pij->pj', w, fit.sensitivity[n:][ids])
    var += np.einsum('pi,ij,pj->p', slope, fit.theta_covariance, slope)
    assert var.min() >= 0
    sigma = np.exp(eta + .5 * var)

    dm, de = shift.reshape(2, n)
    mu_tmc = mu + (w * dm[ids]).sum(axis=1)
    sigma_tmc = sigma * np.exp((w * de[ids]).sum(axis=1))
    return np.array([[mu, mu_tmc], [sigma, sigma_tmc]])


def calculate(country):
    case = ROOT / 'results' / country
    posterior = case / 'mcmc/posterior'
    extent, alpha, land, yy, xx, xy = land_grid(country)
    fit, _, _ = load_saved_fit(country)

    fingerprint = fit.model.source.fingerprint
    for p in [posterior / 'metadata.json',
              case / 'l_mq_tmc/target_identity.json']:
        assert json.loads(p.read_text())['model_fingerprint'] == fingerprint
    with np.load(case / 'l_mq_tmc/TAYLOR_THIRD.npz') as saved:
        shift = saved['field_shift']

    # Evaluate station controls with precisely the same code as map cells.
    source = fit.model.source
    select = np.linspace(0, source.n_stations - 1, 12, dtype=int)
    points = np.vstack((xy, source.data.station_xy[select]))
    ids, w, valid = interpolation(source.mesh, points)
    assert valid[-len(select):].all()
    assert np.all(valid[:len(xy)] | ~land[yy, xx])
    yy, xx = yy[valid[:len(xy)]], xx[valid[:len(xy)]]
    approx = gaussian_means(fit, shift, ids, w)

    eta = np.load(posterior / 'mesh_logsigma.npy', mmap_mode='r')
    mu = np.load(posterior / 'mesh_mu.npy', mmap_mode='r')
    xi = np.load(posterior / 'xi_samples.npy', mmap_mode='r')
    assert mu.shape == eta.shape and eta.shape[:2] == xi.shape
    means = mu.mean(axis=(0, 1), dtype=np.float64)
    ref_mu = (w * means[ids]).sum(axis=1)
    ref_sigma = np.zeros(len(w))
    for chain in eta:
        ref_sigma += scale_sums(np.ascontiguousarray(chain.T), ids, w)

    ref_sigma /= xi.size
    ref = np.stack((ref_mu, ref_sigma))
    gauss_nodes, mass = roots_hermitenorm(64)
    zeta = fit.theta_mean[4] + fit.theta_covariance[4, 4]**.5 * gauss_nodes
    shape = np.dot(mass, source.xi_config.xi_max * np.tanh(zeta)) / mass.sum()
    shapes = np.array([xi.mean(), shape - xi.mean(), shape - xi.mean()])

    base = case / 'l_mq/shared_mq/mq_normalizers.npz'
    with np.load(base) as saved:
        expected = np.exp(saved['base_eta'] + .5 * saved['eta_sd']**2)
        np.testing.assert_allclose(approx[1, 0, -len(select):],
                                   expected[select], rtol=1e-8)
    for i, field in enumerate(('mu', 'eta')):
        path = case / 'comparison' / f'reference_{field}.npy'
        station = np.load(path, mmap_mode='r')[:, select]
        values = station if field == 'mu' else np.exp(station)
        np.testing.assert_allclose(ref[i, -len(select):], values.mean(axis=0),
                                   rtol=1e-9, atol=1e-10)

    values = np.concatenate((ref[:, None], approx - ref[:, None]), axis=1)
    fields = np.full((2, 3, *land.shape), np.nan)
    fields[:, :, yy, xx] = values[:, :, :-len(select)]
    assert np.isfinite(fields[:, :, land]).all()
    return dict(fields=fields, alpha=alpha, extent=extent, shapes=shapes,
                draws=xi.size, stations=source.n_stations, land=land)


def map_image(values, alpha, norm, palette, coast):
    # Preserve the field's color intervals when applying the finer land mask.
    rgb = palette(norm(np.nan_to_num(values)), bytes=True)[:, :, :3]
    image = Image.fromarray(rgb).resize(alpha.shape[::-1],
                                        Image.Resampling.NEAREST)
    rgba = np.array(image.convert('RGBA'))
    rgba[:, :, :3] = np.where(coast[:, :, None], [108, 124, 131],
                              rgba[:, :, :3])
    rgba[:, :, 3] = alpha
    return rgba


def draw_figure(country, data):
    extent, alpha = data['extent'], data['alpha']
    exterior = binary_fill_holes(alpha > 0)
    filled = Image.fromarray((exterior * 255).astype('uint8'))
    inner = np.asarray(filled.filter(ImageFilter.MinFilter(3)))
    coast = exterior & (inner == 0)

    # Keep the projected aspect ratio and allow more height for the UK.
    ratio = (extent[3] - extent[2]) / (extent[1] - extent[0])
    height = 2 * min(2.5, 2.22 * ratio) + 1.35
    fig = plt.figure(figsize=(7.2, height))
    fig.suptitle(f'{TITLES[country]} GEV parameters', y=.985, fontsize=14)
    grid = fig.add_gridspec(2, 1, left=.077, right=.975, bottom=.055,
                            top=.90, hspace=.20)

    titles = ['MCMC mean', 'L-MQ $-$ MCMC', 'L-MQ-TMC $-$ MCMC']
    rows = [(r'Location $\mu$', 'YlGnBu'), (r'Scale $\sigma$', 'YlOrRd')]
    difference = ListedColormap(
        ['#13496b', '#397da0', '#7ab0c4', '#bedbe1', '#faf8ed',
         '#f3d4a9', '#e99b68', '#c65b3b', '#833627'])

    for i, (label, cmap) in enumerate(rows):
        row = grid[i].subgridspec(2, 3, height_ratios=[1, .045],
                                  wspace=.20, hspace=.07)
        pos = np.asarray(DIFF_LEVELS[country][i])
        levels = [np.asarray(MEAN_LEVELS[country][i]), np.r_[-pos[::-1], pos]]
        colors = plt.get_cmap(cmap)(np.linspace(.19, .9, len(levels[0]) - 1))
        palettes = [ListedColormap(colors), difference]
        maps = [plt.cm.ScalarMappable(BoundaryNorm(edges, pal.N), pal)
                for edges, pal in zip(levels, palettes)]

        for j, title in enumerate(titles):
            ax = fig.add_subplot(row[0, j])
            key = int(j > 0)
            values = data['fields'][i, j]
            surface = values[data['land']]
            assert levels[key][0] <= surface.min()
            assert surface.max() <= levels[key][-1]
            image = map_image(values, alpha, maps[key].norm, palettes[key],
                              coast)
            ax.imshow(image, extent=extent, origin='lower',
                      interpolation='antialiased')
            ax.set_aspect('equal', adjustable='datalim')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f'{label} ({UNITS[country]})', labelpad=4)

        ticks = [levels[0][::2], np.r_[-pos[::-2], 0., pos[::2]]]
        for key, slot in enumerate((row[1, 0], row[1, 1:])):
            bar = fig.colorbar(maps[key], cax=fig.add_subplot(slot),
                               orientation='horizontal', spacing='uniform')
            bar.set_ticks(ticks[key], labels=['$%g$' % v for v in ticks[key]])
            bar.ax.tick_params(length=2, width=.5, pad=2)
            bar.outline.set_linewidth(.5)

    stem = OUTPUT / f'gev_parameter_means_{country.lower()}'
    fig.savefig(stem.with_suffix('.pdf'), dpi=320)
    fig.savefig(stem.with_suffix('.png'), dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in BOUNDARIES:
        data = calculate(name)
        draw_figure(name, data)
        mean, mq, tmc = data['shapes']
        print(f'{name} shape: MCMC {mean:.5f}, L-MQ minus MCMC {mq:+.6f}, '
              f'L-MQ-TMC minus MCMC {tmc:+.6f}')
