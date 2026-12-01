"""Plot area-weighted regional posteriors from completed temporary outputs.

Credible bands describe the distribution of the draw-wise exceedance
fraction at each threshold. They are neither mean MCSEs nor simultaneous
bands. Every CDF and interval uses the saved draws without Gaussian fits.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE / 'cache/matplotlib'))
if Path('/Library/TeX/texbin').is_dir():
    os.environ['PATH'] = '/Library/TeX/texbin:' + os.environ.get('PATH', '')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COUNTRIES = ['UK', 'France', 'Canada']
METHODS = ['MCMC', 'MQ', 'TAYLOR_THIRD', 'VBC']
LABELS = dict(MCMC='MCMC', MQ='L-MQ', TAYLOR_THIRD='L-MQ-TMC',
              VBC='L-MQ-VBC')
COLORS = dict(MCMC='black', MQ='C0', TAYLOR_THIRD='C1', VBC='C2')
STYLES = dict(MCMC='-', MQ='--', TAYLOR_THIRD='-', VBC='-.')
UNITS = dict(UK=r'\mathrm{mm}', France=r'{}^{\circ}\mathrm{C}',
             Canada=r'\mathrm{cm}')
UNIT_NAMES = dict(UK='mm', France='degrees Celsius', Canada='cm')
OBSERVATIONS = dict(
    UK='Annual maximum daily rainfall',
    France='Annual maximum daily maximum temperature',
    Canada='Annual maximum monthly snowfall total')
plt.rcParams['text.usetex'] = True
plt.rcParams.update({'font.family': 'serif', 'font.size': 11,
                     'axes.titlesize': 12, 'legend.fontsize': 10,
                     'pdf.fonttype': 42, 'savefig.dpi': 180})


def read_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tex_escape(value):
    escapes = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
               '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
               '^': r'\textasciicircum{}', '\\': r'\textbackslash{}'}
    return ''.join(escapes.get(char, char) for char in str(value))


def available_country(country):
    folder = HERE / 'outputs' / country
    marker = folder / 'complete.json'
    if not marker.exists():
        return False, 'No complete.json marker'
    report = read_json(marker)
    if not report.get('complete', False):
        return False, 'Completion marker is false'
    paths = [folder / name for name in ['regions.json', 'thresholds.npy']]
    paths += [folder / method / name for method in METHODS
              for name in ['area_average.npy', 'exceedance.npy']]
    missing = [str(path.relative_to(HERE)) for path in paths
               if not path.exists()]
    return not missing, 'Missing: ' + ', '.join(missing) if missing else ''


def load_country(country):
    folder = HERE / 'outputs' / country
    ready, reason = available_country(country)
    if not ready:
        raise ValueError(country + ': ' + reason)
    regions = read_json(folder / 'regions.json')
    if (not isinstance(regions, list) or not regions
            or any(not {'region_id', 'region'} <= set(row)
                   for row in regions)):
        raise ValueError('regions.json must list region_id and region')
    if len({row['region_id'] for row in regions}) != len(regions):
        raise ValueError('Region identifiers must be unique')
    thresholds = np.load(folder / 'thresholds.npy', allow_pickle=False)
    if (thresholds.ndim != 1 or len(thresholds) < 2
            or not np.isfinite(thresholds).all()
            or np.any(np.diff(thresholds) <= 0)):
        raise ValueError('Thresholds must be finite and strictly increasing')
    arrays = {}
    for method in METHODS:
        average = np.load(folder / method / 'area_average.npy', mmap_mode='r')
        fraction = np.load(folder / method / 'exceedance.npy', mmap_mode='r')
        if average.ndim != 2 or average.shape[1] != len(regions):
            raise ValueError('Invalid regional average shape: ' + method)
        if fraction.shape != (len(average), len(regions), len(thresholds)):
            raise ValueError('Invalid exceedance array shape: ' + method)
        if not len(average) or not np.isfinite(average).all():
            raise ValueError('Empty or nonfinite regional averages: ' + method)
        arrays[method] = dict(average=average, fraction=fraction)
    return folder, regions, thresholds, arrays


def posterior_summary(values):
    values = np.asarray(values, dtype=float)
    lower, median, upper = np.quantile(values, [.025, .5, .975],
                                       method='inverted_cdf')
    q25, q75 = np.quantile(values, [.25, .75], method='inverted_cdf')
    return dict(draws=len(values), empirical_mean=float(values.mean()),
        empirical_sd=float(values.std(ddof=1)), q025=float(lower),
        median=float(median), q975=float(upper), q25=float(q25),
        q75=float(q75), IQR=float(q75 - q25),
        moment_scope='Mean and SD are empirical finite-run summaries; '
                     'finite posterior population moments are not assumed.')


def fraction_summary(values, block_size=32):
    count = values.shape[1]
    result = np.empty((4, count))
    previous = None
    for first in range(0, count, block_size):
        stop = min(first + block_size, count)
        block = np.asarray(values[:, first:stop])
        if (not np.isfinite(block).all() or block.min() < -1e-10
                or block.max() > 1 + 1e-10):
            raise ValueError('Exceedance fractions must be finite in [0,1]')
        if np.any(np.diff(block, axis=1) > 1e-10):
            raise ValueError('Draw-wise exceedance fractions must decrease')
        if previous is not None and np.any(block[:, 0] > previous + 1e-10):
            raise ValueError('Exceedance increases at a threshold boundary')
        result[0, first:stop] = block.mean(axis=0, dtype=np.float64)
        result[1:, first:stop] = np.quantile(block, [.025, .5, .975], axis=0,
                                            method='inverted_cdf')
        previous = block[:, -1].copy()
    return result


def panel_grid(count):
    if count == 1:
        return 1, 1, (7.5, 4.8)
    columns = 2 if count <= 4 else 3
    rows = (count + columns - 1) // columns
    return rows, columns, (5.0 * columns, 3.9 * rows)


def finish_figure(fig, axes, title, footer, rows, columns):
    fig.suptitle(title, fontsize=14, y=.995)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4,
               frameon=False, bbox_to_anchor=(.5, .055))
    fig.text(.5, .012, footer, ha='center', va='bottom', fontsize=9)
    fig.tight_layout(rect=(0, .105, 1, .96), h_pad=1.4, w_pad=1.2)


def save_figure(fig, prefix):
    paths = []
    for suffix in ['pdf', 'png']:
        path = prefix.with_suffix('.' + suffix)
        fig.savefig(path, bbox_inches='tight')
        paths.append(path)
    plt.close(fig)
    return paths


def cdf_panel(ax, samples):
    lower, upper = [], []
    for method in METHODS:
        values = np.asarray(samples[method])
        ordered = np.sort(values)
        probability = np.arange(1, len(values) + 1) / len(values)
        ax.step(ordered, probability, where='post', color=COLORS[method],
                 linestyle=STYLES[method], linewidth=1.5,
                 label=LABELS[method])
        limits = np.quantile(values, [.001, .999], method='inverted_cdf')
        lower.append(limits[0])
        upper.append(limits[1])
    limits = [float(min(lower)), float(max(upper))]
    span = limits[1] - limits[0]
    pad = .035 * span if span else max(abs(limits[0]) * .01, 1e-4)
    ax.set_xlim(limits[0] - pad, limits[1] + pad)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.grid(alpha=.17)
    return dict(posterior_quantile_limits=limits,
                displayed_xlim=list(ax.get_xlim()))


def plot_averages(country, regions, arrays, folder):
    rows, columns, size = panel_grid(len(regions))
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False,
                              sharey=True)
    summaries, limits = [], []
    for index, region in enumerate(regions):
        ax = axes.flat[index]
        samples = {method: data['average'][:, index]
                   for method, data in arrays.items()}
        limits.append(dict(region_id=region['region_id'],
                           **cdf_panel(ax, samples)))
        ax.set_title(tex_escape(region['region']))
        if index % columns == 0:
            ax.set_ylabel('Posterior CDF')
        if index // columns == rows - 1:
            ax.set_xlabel('Area-averaged return level '
                           + r'($' + UNITS[country] + '$)')
        for method, values in samples.items():
            summaries.append(dict(country=country,
                region_id=region['region_id'], region=region['region'],
                physical_area_km2=region.get('physical_area_km2'),
                method=method,
                method_label=LABELS[method], unit=UNIT_NAMES[country],
                **posterior_summary(values)))
    for ax in list(axes.flat)[len(regions):]:
        ax.set_visible(False)
    footer = (OBSERVATIONS[country] + '. Full draws define each CDF; '
              r'axes span method-specific 0.1--99.9\% quantiles.')
    finish_figure(fig, axes, country + ': area-averaged 100-year '
                   'return levels', footer, rows, columns)
    paths = save_figure(fig, folder / f'{country}_area_average_cdfs')
    path = folder / f'{country}_area_average_summary.csv'
    pd.DataFrame(summaries).to_csv(path, index=False)
    return paths + [path], limits


def plot_contrasts(country, regions, arrays, folder):
    pairs = list(combinations(range(len(regions)), 2))
    rows, columns, size = panel_grid(len(pairs))
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False,
                              sharey=True)
    summaries, limits = [], []
    for index, (left, right) in enumerate(pairs):
        ax = axes.flat[index]
        samples = {method: data['average'][:, left]
                   - data['average'][:, right]
                   for method, data in arrays.items()}
        title = regions[left]['region'] + ' minus ' + regions[right]['region']
        if len(title) > 42:
            title = (regions[left]['region'] + '\nminus '
                      + regions[right]['region'])
        ax.set_title(tex_escape(title))
        limits.append(dict(left=regions[left]['region_id'],
            right=regions[right]['region_id'], **cdf_panel(ax, samples)))
        ax.axvline(0, color='.5', linestyle=':', linewidth=.8)
        if index % columns == 0:
            ax.set_ylabel('Posterior CDF')
        if index // columns == rows - 1:
            ax.set_xlabel('Area-average contrast '
                           + r'($' + UNITS[country] + '$)')
        for method, values in samples.items():
            summaries.append(dict(country=country,
                left_region_id=regions[left]['region_id'],
                left_region=regions[left]['region'],
                right_region_id=regions[right]['region_id'],
                right_region=regions[right]['region'], method=method,
                method_label=LABELS[method], unit=UNIT_NAMES[country],
                posterior_probability_positive=float(np.mean(values > 0)),
                **posterior_summary(values)))
    for ax in list(axes.flat)[len(pairs):]:
        ax.set_visible(False)
    footer = ('Each contrast subtracts same-draw regional area averages. '
              r'Axes span method-specific 0.1--99.9\% quantiles.')
    finish_figure(fig, axes, country + ': contrasts of area-averaged '
                   '100-year return levels', footer, rows, columns)
    paths = save_figure(fig, folder / f'{country}_area_average_contrasts')
    path = folder / f'{country}_contrast_summary.csv'
    pd.DataFrame(summaries).to_csv(path, index=False)
    return paths + [path], limits


def plot_exceedance(country, regions, thresholds, arrays, folder):
    rows, columns, size = panel_grid(len(regions))
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False,
                              sharex=True, sharey=True)
    summaries = []
    for index, region in enumerate(regions):
        ax = axes.flat[index]
        ax.set_title(tex_escape(region['region']))
        for method, data in arrays.items():
            summary = fraction_summary(data['fraction'][:, index, :])
            mean, lower, median, upper = summary
            ax.fill_between(thresholds, lower, upper, color=COLORS[method],
                              alpha=.12 if method == 'MCMC' else .09,
                              linewidth=0)
            ax.plot(thresholds, mean, color=COLORS[method],
                      linestyle=STYLES[method], linewidth=1.6,
                      label=LABELS[method])
            for k, threshold in enumerate(thresholds):
                summaries.append(dict(country=country,
                    region_id=region['region_id'], region=region['region'],
                    physical_area_km2=region.get('physical_area_km2'),
                    method=method, method_label=LABELS[method],
                    threshold=float(threshold), unit=UNIT_NAMES[country],
                    draws=len(data['fraction']), mean=float(mean[k]),
                    q025=float(lower[k]), median=float(median[k]),
                    q975=float(upper[k]),
                    interval='Pointwise 95% posterior credible interval'))
        if index % columns == 0:
            ax.set_ylabel(r'Exceedance area fraction $A_R(X)$')
        if index // columns == rows - 1:
            ax.set_xlabel(r'Return-level threshold $X$ ($'
                           + UNITS[country] + '$)')
        ax.set_xlim(float(thresholds[0]), float(thresholds[-1]))
        ax.set_ylim(-.015, 1.015)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.grid(alpha=.17)
    for ax in list(axes.flat)[len(regions):]:
        ax.set_visible(False)
    footer = (OBSERVATIONS[country] + '. Lines: posterior mean of '
              r'$A_R(X)$. Shading: pointwise 95\% posterior '
              'credible intervals.')
    finish_figure(fig, axes, country + ': area exceeding a 100-year '
                   'return-level threshold', footer, rows, columns)
    paths = save_figure(fig, folder / f'{country}_exceedance_area')
    path = folder / f'{country}_exceedance_summary.csv'
    pd.DataFrame(summaries).to_csv(path, index=False)
    return paths + [path]


def plot_country(country):
    source, regions, thresholds, arrays = load_country(country)
    folder = HERE / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    average_paths, average_limits = plot_averages(country, regions, arrays,
                                                  folder)
    contrast_paths, contrast_limits = plot_contrasts(country, regions, arrays,
                                                     folder)
    fraction_paths = plot_exceedance(country, regions, thresholds, arrays,
                                      folder)
    paths = average_paths + contrast_paths + fraction_paths
    inputs = [source / name for name in ['regions.json', 'thresholds.npy',
                                         'complete.json']]
    if (source / 'configuration.json').exists():
        inputs += [source / 'configuration.json']
    inputs += [source / method / name for method in METHODS
               for name in ['area_average.npy', 'exceedance.npy']]
    return dict(plotted_utc=datetime.now(timezone.utc).isoformat(),
        regions=regions, thresholds=len(thresholds),
        methods={method: dict(label=LABELS[method],
            draws=len(data['average'])) for method, data in arrays.items()},
        country=country, unit=UNIT_NAMES[country],
        block_maximum_observation=OBSERVATIONS[country],
        average_cdf_limits=average_limits, contrast_cdf_limits=contrast_limits,
        cdf_display='Union of method-specific 0.1--99.9% posterior quantiles '
                    'with 3.5% padding; full draws define each empirical CDF.',
        quantile_method='inverted_cdf',
        exceedance_interval='Pointwise posterior quantiles of the '
                            'draw-wise area fraction at each fixed threshold',
        intervals_are_not_mcse=True, simultaneous_band=False,
        gaussian_assumption=False, same_draw_region_contrasts=True,
        unbounded_functional_primary_summaries='Empirical CDFs, medians, '
            'posterior quantiles, IQRs and contrast sign probabilities',
        unbounded_moment_scope='Area-average and contrast means/SDs are '
            'empirical finite-run summaries; finite posterior population '
            'moments are not assumed or certified.',
        bounded_exceedance_mean='A(X) is in [0,1], so its posterior mean '
            'exists independently of unbounded return-level moments.',
        text_usetex=bool(plt.rcParams['text.usetex']),
        outputs={str(path.relative_to(HERE)): file_hash(path)
                 for path in paths},
        inputs={str(path.relative_to(HERE)): file_hash(path)
                for path in inputs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('countries', nargs='*', choices=COUNTRIES,
                        default=COUNTRIES)
    args = parser.parse_args()
    path = HERE / 'plot_manifest.json'
    manifest = read_json(path) if path.exists() else dict(countries={})
    processed, skipped = [], {}
    for country in args.countries:
        ready, reason = available_country(country)
        if not ready:
            skipped[country] = reason
            print('Skipping', country + ':', reason, flush=True)
            continue
        print('Plotting', country, flush=True)
        manifest['countries'][country] = plot_country(country)
        processed.append(country)
    if not processed:
        print('No completed requested country outputs are available.')
        return
    manifest.update(updated_utc=datetime.now(timezone.utc).isoformat(),
        requested_countries=args.countries, processed_countries=processed,
        skipped_countries=skipped, script_sha256=file_hash(Path(__file__)))
    temporary = path.with_suffix('.json.tmp')
    text = json.dumps(manifest, indent=2, allow_nan=False) + '\n'
    temporary.write_text(text)
    temporary.replace(path)
    print('Saved', path, flush=True)


if __name__ == '__main__':
    main()
