"""Plot saved-threshold exceedance differences and accuracy on a p axis."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from plot_results import (COLORS, COUNTRIES, HERE, LABELS, METHODS, STYLES,
                          available_country, file_hash, panel_grid, read_json,
                          save_figure, tex_escape)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

APPROXIMATIONS = METHODS[1:]
P_MIN, P_MAX = .02, .98


def load_profiles(country):
    ready, reason = available_country(country)
    if not ready:
        raise ValueError(country + ': ' + reason)
    source = HERE / 'outputs' / country
    regions = read_json(source / 'regions.json')
    thresholds = np.load(source / 'thresholds.npy')
    path = HERE / 'assessments' / country / 'curve_accuracy.csv'
    metrics_path = path.with_name('metrics_provenance.json')
    metrics = read_json(metrics_path)
    if metrics['outputs'][str(path.relative_to(HERE))] != file_hash(path):
        raise ValueError('Curve assessment fingerprint differs')
    frame = pd.read_csv(path, float_precision='round_trip')
    required = ['region_id', 'threshold_index', 'threshold', 'method', 'p',
        'D', 'S', 'L', 'U', 'DS_defined', 'in_central_p_window',
        'reference_mean', 'reference_sd',
        'reference_q025', 'reference_q975', 'approximate_mean',
        'approximate_q025', 'approximate_q975',
        'reference_max_integration_width']
    if not set(required) <= set(frame):
        raise ValueError('Curve assessment does not contain profile columns')
    result = {}
    for region in regions:
        methods = {}
        for method in APPROXIMATIONS:
            rows = frame[(frame.region_id == region['region_id'])
                         & (frame.method == method)].sort_values(
                             'threshold_index', kind='stable')
            if not np.array_equal(rows.threshold_index, np.arange(
                    len(thresholds))):
                raise ValueError('Missing/duplicate threshold indices')
            np.testing.assert_allclose(rows.threshold, thresholds,
                                       rtol=0, atol=1e-10)
            if (not np.isfinite(rows.p).all() or rows.p.min() < -1e-10
                    or rows.p.max() > 1 + 1e-10):
                raise ValueError('Invalid posterior mean p coordinate')
            np.testing.assert_allclose(rows.p, rows.reference_mean,
                                       rtol=0, atol=0)
            np.testing.assert_array_equal(rows.in_central_p_window,
                (rows.p >= P_MIN) & (rows.p <= P_MAX))
            defined = rows.DS_defined.to_numpy(dtype=bool)
            if (not np.isfinite(rows.loc[defined, ['D', 'S']]).all().all()
                    or not rows.loc[~defined, ['D', 'S']].isna().all().all()):
                raise ValueError('D/S definition flags disagree')
            methods[method] = rows
        for method in APPROXIMATIONS[1:]:
            np.testing.assert_array_equal(methods[method].p,
                                            methods['MQ'].p)
        order = np.argsort(methods['MQ'].p.to_numpy(), kind='stable')
        result[region['region_id']] = {method: rows.iloc[order]
            for method, rows in methods.items()}
    inputs = [path, metrics_path, source / 'configuration.json',
              source / 'regions.json', source / 'thresholds.npy']
    return regions, result, inputs


def finish_plot(fig, title, handles, labels, footer):
    height = fig.get_size_inches()[1]
    fig.suptitle(title, y=.998, fontsize=14)
    fig.supxlabel(r'MCMC posterior mean exceedance fraction '
                  r'$p=\mathrm{E}_{\mathrm{MCMC}}[A_R(X)]$', y=.72 / height)
    fig.legend(handles, labels, ncol=len(labels), loc='lower center',
               bbox_to_anchor=(.5, .36 / height), frameon=False, fontsize=10)
    fig.text(.5, .02 / height, footer, ha='center', va='bottom', fontsize=9)
    fig.tight_layout(rect=(0, 1.12 / height, 1, .95), h_pad=1.4, w_pad=1.2)


def difference_plot(country, regions, data, folder):
    rows, columns, size = panel_grid(len(regions))
    size = (size[0], max(size[1], 4.8))
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False,
                              sharex=True, sharey=True)
    for index, region in enumerate(regions):
        ax = axes.flat[index]
        values = data[region['region_id']]
        reference = values['MQ'].loc[values['MQ'].in_central_p_window]
        p, center = reference.p.to_numpy(), reference.reference_mean.to_numpy()
        ax.fill_between(p, reference.reference_q025.to_numpy() - center,
                         reference.reference_q975.to_numpy() - center,
                         color='.55',
                         alpha=.25, linewidth=0, zorder=0)
        ax.axhline(0, color='black', linewidth=.8)
        for method in APPROXIMATIONS:
            current = values[method].loc[
                values[method].in_central_p_window]
            ax.fill_between(p, current.approximate_q025.to_numpy() - center,
                current.approximate_q975.to_numpy() - center,
                color=COLORS[method],
                alpha=.13, linewidth=0)
            ax.plot(p, current.approximate_mean.to_numpy() - center,
                color=COLORS[method],
                linestyle=STYLES[method], linewidth=1.2, marker='.',
                markersize=2)
        for endpoint in ['reference_q025', 'reference_q975']:
            ax.plot(p, reference[endpoint].to_numpy() - center,
                    color='.3', linewidth=.8, zorder=4)
        ax.set_title(tex_escape(region['region']))
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.grid(alpha=.16)
        if index % columns == 0:
            ax.set_ylabel('Area fraction minus MCMC mean')
    for ax in list(axes.flat)[len(regions):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=COLORS[method],
        linestyle=STYLES[method]) for method in APPROXIMATIONS]
    handles += [Patch(facecolor='.55', edgecolor='.3', alpha=.25)]
    labels = [LABELS[method] for method in APPROXIMATIONS]
    labels += [r'MCMC 95\% credible interval']
    footer = ('Lines: mean differences. Bands: pointwise posterior '
              r'95\% credible intervals recentered by the MCMC mean.'
              '\nOnly saved thresholds with '
              r'$0.02\leq p\leq0.98$; duplicate p retained. '
              'A skewed or atomic credible band may exclude zero.')
    finish_plot(fig, country + ': exceedance-area differences', handles,
                 labels, footer)
    return save_figure(fig, folder / f'{country}_exceedance_difference')


def profile_scales(data):
    values = {key: np.concatenate([method.loc[
        method.in_central_p_window, key].to_numpy()
        for region in data.values() for method in region.values()])
        for key in ['D', 'S']}
    scales = {}
    for key, vector in values.items():
        finite = vector[np.isfinite(vector)]
        maximum = float(np.max(np.abs(finite))) if len(finite) else None
        scales[key] = dict(scale='symlog' if maximum is not None
            and maximum > 20 else 'linear', linthresh=1,
            largest_absolute_saved_value=maximum)
    tails = np.concatenate([method.loc[method.in_central_p_window,
        ['L', 'U']].to_numpy().ravel() for region in data.values()
        for method in region.values()])
    maximum = float(tails.max()) if len(tails) else 0.
    upper = min(1.02, max(.05, maximum) * 1.12 + .005)
    scales['tail_content'] = dict(scale='linear',
        displayed_ylim=[-.005, upper], largest_saved_value=maximum,
        contains_all_plotted_values=True, includes_guides=[.025, .05])
    return scales


def profiles_plot(country, regions, data, folder):
    scales = profile_scales(data)
    size = (14.5, 3.2 * len(regions))
    fig, axes = plt.subplots(len(regions), 3, figsize=size,
                              squeeze=False, sharex=True, sharey='col')
    for row, region in enumerate(regions):
        values = data[region['region_id']]
        for method, full in values.items():
            current = full.loc[full.in_central_p_window]
            for column, key in enumerate(['D', 'S']):
                axes[row, column].plot(current.p, current[key],
                    color=COLORS[method], linestyle=STYLES[method],
                    linewidth=1.1, marker='.', markersize=2)
            for key, style in [('L', '-'), ('U', '--')]:
                axes[row, 2].plot(current.p, current[key],
                    color=COLORS[method], linestyle=style,
                    linewidth=1.1, marker='.', markersize=2)
        axes[row, 0].set_ylabel(tex_escape(region['region']))
        for column, key in enumerate(['D', 'S']):
            ax = axes[row, column]
            if scales[key]['scale'] == 'symlog':
                ax.set_yscale('symlog', linthresh=1)
            ax.axhline(column, color='black', linewidth=.8)
            if row == 0:
                suffix = '\n(symmetric log scale)' if scales[key][
                    'scale'] == 'symlog' else ''
                ax.set_title('$' + key + '(X)$' + suffix)
        axes[row, 2].axhline(.05, color='black', linestyle=':', linewidth=.9)
        axes[row, 2].axhline(.025, color='.5', linestyle=':', linewidth=.7)
        axes[row, 2].set_ylim(scales['tail_content']['displayed_ylim'])
        if row == 0:
            axes[row, 2].set_title('Strict reference tail content\n'
                                    r'solid: $L(X)$; dashed: $U(X)$')
        for ax in axes[row]:
            ax.set_xlim(0, 1)
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.grid(alpha=.16)
    handles = [Line2D([], [], color=COLORS[method])
               for method in APPROXIMATIONS]
    handles += [Line2D([], [], color='black', linestyle=':')]
    labels = [LABELS[method] for method in APPROXIMATIONS] + ['0.05 guide']
    footer = (r'$D/S$ gaps: reference retained range $\leq10^{-12}$. '
              r'Plotted $0.02\leq p\leq0.98$; all thresholds saved in CSV.'
              '\nGray dotted tail guide: 0.025 nominal; atoms may give '
              'smaller strict tails. Saved integral midpoints are used.')
    finish_plot(fig, country + ': exceedance-area accuracy profiles', handles,
                 labels, footer)
    paths = save_figure(fig, folder / f'{country}_exceedance_profiles')
    return paths, scales


def plot_country(country):
    regions, data, inputs = load_profiles(country)
    folder = HERE / 'figures'
    folder.mkdir(exist_ok=True)
    paths = difference_plot(country, regions, data, folder)
    profile_paths, scales = profiles_plot(country, regions, data, folder)
    paths += profile_paths
    coordinates = []
    for region in regions:
        current = data[region['region_id']]['MQ']
        columns = ['threshold_index', 'threshold', 'p', 'reference_sd',
            'reference_range', 'DS_defined', 'reference_variation_status',
            'in_central_p_window',
            'reference_max_integration_width',
            'reference_mean_integration_width']
        frame = current[columns].copy()
        frame.insert(0, 'region_id', region['region_id'])
        frame.insert(1, 'region', region['region'])
        coordinates.append(frame)
    path = folder / f'{country}_exceedance_p_coordinates.csv'
    pd.concat(coordinates, ignore_index=True).to_csv(path, index=False)
    paths.append(path)
    return dict(plotted_utc=datetime.now(timezone.utc).isoformat(),
        inputs={str(path.relative_to(HERE)): file_hash(path)
                for path in inputs},
        outputs={str(path.relative_to(HERE)): file_hash(path)
                 for path in paths},
        metadata=dict(script_sha256=file_hash(Path(__file__)),
            p_definition='MCMC posterior mean A(X) at the same threshold',
            p_domain=[0, 1], sort='Stable ascending p; duplicates retained',
            p_min=P_MIN, p_max=P_MAX, display_selection_only=True,
            plotted_threshold_counts={key: int(value['MQ'].
                in_central_p_window.sum()) for key, value in data.items()},
            regridding=False, interpolation=False,
            rendering='Saved coordinates and their connecting segments only',
            thresholds_per_region={key: len(value['MQ'])
                                   for key, value in data.items()},
            duplicate_p_counts={key: int(value['MQ'].p.duplicated().sum())
                                for key, value in data.items()},
            undefined_DS_counts={key: int((~value['MQ'].DS_defined).sum())
                                 for key, value in data.items()},
            standardized_profile_scales=scales,
            bands='Pointwise posterior 95% quantiles minus the same-threshold '
                  'MCMC mean; not MCSEs or simultaneous bands.',
            skew_atoms='A centered equal-tail credible band need not cross '
                       'zero. Compare with the recentered reference band.',
            numerical_scope='Saved integration midpoints are used. Absolute '
                'A integration bounds do not become uniform D/S or strict '
                'tail-probability bounds, especially near p=0/1. Width '
                'summaries and reference SD are saved beside coordinates.',
            p_spacing='p coordinates need not be uniformly spaced and do '
                      'not uniquely identify X when p repeats.',
            text_usetex=bool(plt.rcParams['text.usetex'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('countries', nargs='*', choices=COUNTRIES,
                        default=COUNTRIES)
    args = parser.parse_args()
    path = HERE / 'plot_manifest.json'
    manifest = read_json(path)
    for country in args.countries:
        if country not in manifest['countries']:
            raise ValueError('Make original country plots first: '
                             + country)
        report = plot_country(country)
        current = manifest['countries'][country]
        current['inputs'].update(report['inputs'])
        current['outputs'].update(report['outputs'])
        current['exceedance_p_axis'] = report['metadata']
        print(country, 'difference/profile plots complete', flush=True)
    manifest['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_suffix('.json.tmp')
    text = json.dumps(manifest, indent=2, allow_nan=False) + '\n'
    temporary.write_text(text)
    temporary.replace(path)


if __name__ == '__main__':
    main()
