"""Build manuscript composites from frozen regional posterior outputs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/regional_area_experiments'
sys.path.insert(0, str(SOURCE))

from plot_results import (COLORS, COUNTRIES, LABELS, METHODS, STYLES, UNITS,
                          cdf_panel, file_hash, load_country,
                          posterior_summary, read_json)
from plot_exceedance_profiles import load_profiles

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

OUTPUT = ROOT / 'experiments/area_figures'
AUDIT = ROOT / 'experiments/area_tables'
HEADLINES = {
    'UK': ['scotland', 'england'],
    'France': ['hauts_de_france', 'provence_alpes_cote_d_azur'],
    'Canada': ['atlantic', 'prairies']}
NAMES = {
    'scotland': 'Scotland', 'england': 'England',
    'hauts_de_france': 'Hauts-de-France',
    'provence_alpes_cote_d_azur': r"Provence--Alpes--C\^ote d'Azur",
    'atlantic': 'Atlantic', 'prairies': 'Prairies'}
SHORT = {'UK': ['Scotland', 'England'], 'France': ['HDF', 'PACA'],
         'Canada': ['Atlantic', 'Prairies']}
THRESHOLDS = {'UK': 100., 'France': 40., 'Canada': 100.}
plt.rcParams['text.usetex'] = True
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5,
                     'axes.labelsize': 9, 'legend.fontsize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'lines.linewidth': 1.2, 'font.family': 'serif'})


def reference_profiles(rows, fraction, region_index):
    reference = rows.copy()
    for suffix in ['mean', 'q025', 'q975', 'sd']:
        reference['approximate_' + suffix] = reference['reference_' + suffix]
    reference['D'] = np.where(reference.DS_defined, 0., np.nan)
    reference['S'] = np.where(reference.DS_defined, 1., np.nan)
    reference['method'] = 'MCMC'

    for first in range(0, len(reference), 32):
        current = reference.iloc[first:first + 32]
        indices = current.threshold_index.to_numpy(dtype=int)
        values = np.asarray(fraction[:, region_index, indices])
        low = current.reference_q025.to_numpy()
        high = current.reference_q975.to_numpy()
        reference.loc[current.index, 'L'] = (values < low).mean(axis=0)
        reference.loc[current.index, 'U'] = (values > high).mean(axis=0)

    return reference


def load_data():
    manifest = read_json(SOURCE / 'plot_manifest.json')
    data, inputs = {}, {}
    for country in COUNTRIES:
        frozen = manifest['countries'][country]['inputs']
        for relative, expected in frozen.items():
            path = SOURCE / relative
            actual = file_hash(path)
            if actual != expected:
                raise ValueError('Frozen regional input changed: ' + str(path))
            inputs[str(path.relative_to(ROOT))] = actual

        folder, regions, thresholds, arrays = load_country(country)
        _, profiles, paths = load_profiles(country)
        indices = {row['region_id']: index
                   for index, row in enumerate(regions)}
        for region_id in HEADLINES[country]:
            current = profiles[region_id]
            current['MCMC'] = reference_profiles(current['MQ'],
                arrays['MCMC']['fraction'], indices[region_id])

        for path in paths:
            inputs[str(path.relative_to(ROOT))] = file_hash(path)
        data[country] = dict(regions=regions, indices=indices, arrays=arrays,
                             profiles=profiles, thresholds=thresholds)

    return data, inputs


def method_legend(fig, difference=False):
    handles = [Line2D([], [], color=COLORS[key], linestyle=STYLES[key],
                       linewidth=1.5) for key in METHODS]
    if difference:
        handles[0] = Patch(facecolor='.65', edgecolor='.25', alpha=.3)
    fig.legend(handles, [LABELS[key] for key in METHODS], ncol=4,
               loc='lower center', bbox_to_anchor=(.52, .015),
               frameon=False, columnspacing=1.7, handlelength=2.7)


def save_plot(fig, name):
    paths = []
    for extension in ['pdf', 'png']:
        path = OUTPUT / (name + '.' + extension)
        fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=.04)
        paths.append(path)
    plt.close(fig)
    return paths


def cdf_figure(data):
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.0), sharey='row')
    fig.subplots_adjust(left=.09, right=.985, bottom=.11, top=.95,
                        wspace=.25, hspace=.53)
    limits = {}
    for row, country in enumerate(COUNTRIES):
        case = data[country]
        left, right = HEADLINES[country]
        i, j = case['indices'][left], case['indices'][right]
        samples = [{key: value['average'][:, index]
                    for key, value in case['arrays'].items()}
                   for index in [i, j]]
        samples += [{key: value['average'][:, i] - value['average'][:, j]
                     for key, value in case['arrays'].items()}]
        names = [NAMES[left], NAMES[right],
                 SHORT[country][0] + ' minus ' + SHORT[country][1]]
        limits[country] = []
        for col, current in enumerate(samples):
            ax = axes[row, col]
            limits[country].append(cdf_panel(ax, current))
            ax.set_title(names[col], pad=6)
            symbol = (r'$\overline z_R$' if col < 2 else
                      r'$\overline z_{R_1}-\overline z_{R_2}$')
            ax.set_xlabel(symbol
                          + r' ($' + UNITS[country] + r'$)')
            ax.xaxis.set_major_locator(MaxNLocator(4))
            if col == 0:
                ax.set_ylabel(country + '\nPosterior CDF')
    method_legend(fig)
    return save_plot(fig, 'area_regional_cdfs'), limits


def difference_figure(data):
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.0),
                              sharex=True, sharey='row')
    fig.subplots_adjust(left=.10, right=.985, bottom=.14, top=.95,
                        wspace=.15, hspace=.35)
    for row, country in enumerate(COUNTRIES):
        for col, region_id in enumerate(HEADLINES[country]):
            ax = axes[row, col]
            profiles = data[country]['profiles'][region_id]
            reference = profiles['MCMC']
            reference = reference.loc[reference.in_central_p_window]
            p = reference.p.to_numpy()
            center = reference.reference_mean.to_numpy()
            ax.fill_between(p, reference.reference_q025.to_numpy() - center,
                reference.reference_q975.to_numpy() - center,
                color='.6', alpha=.25, linewidth=0, zorder=0)
            ax.axhline(0, color='black', linewidth=.9)
            for key in METHODS[1:]:
                values = profiles[key]
                values = values.loc[values.in_central_p_window]
                np.testing.assert_array_equal(values.p, p)
                ax.fill_between(p,
                    values.approximate_q025.to_numpy() - center,
                    values.approximate_q975.to_numpy() - center,
                    color=COLORS[key], alpha=.10, linewidth=0)
                ax.plot(p, values.approximate_mean.to_numpy() - center,
                        color=COLORS[key], linestyle=STYLES[key])
            for endpoint in ['reference_q025', 'reference_q975']:
                ax.plot(p, reference[endpoint].to_numpy() - center,
                        color='.35', linewidth=.65, zorder=4)
            ax.set_title(NAMES[region_id], pad=6)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.grid(alpha=.14)
            if col == 0:
                ax.set_ylabel(country + '\n'
                              r'$A_R(X)-\mathrm{E}_{\mathrm{MCMC}}A_R(X)$')
    fig.supxlabel(r'$p=\mathrm{E}_{\mathrm{MCMC}}[A_R(X)]$', y=.08,
                  fontsize=10)
    method_legend(fig, difference=True)
    return save_plot(fig, 'area_exceedance_difference')


def profile_figure(data):
    fig, axes = plt.subplots(3, 4, figsize=(7.6, 7.1), sharex=True)
    fig.subplots_adjust(left=.07, right=.99, bottom=.14, top=.93,
                        wspace=.35, hspace=.62)
    for row, country in enumerate(COUNTRIES):
        for index, region_id in enumerate(HEADLINES[country]):
            profiles = data[country]['profiles'][region_id]
            for key in METHODS:
                current = profiles[key]
                current = current.loc[current.in_central_p_window]
                for col, metric in enumerate(['D', 'S', 'L', 'U']):
                    axes[row, col].plot(current.p, current[metric],
                        color=COLORS[key], linestyle=['-', '--'][index],
                        linewidth=1.15, zorder=2 if key == 'MCMC' else 3)

        left, right = SHORT[country]
        position = axes[row, 0].get_position()
        title_pad = .055 if row == 0 else .023
        fig.text(.53, position.y1 + title_pad,
                 country + ': ' + left + ' (solid), ' + right + ' (dashed)',
                 ha='center', fontsize=9)
        for col, metric in enumerate(['D', 'S', 'L', 'U']):
            ax = axes[row, col]
            if metric in ['D', 'S']:
                ax.axhline(col, color='.4', linewidth=.7, linestyle=':',
                           zorder=0)
            else:
                for level in [.025, .05]:
                    ax.axhline(level, color='.45', linewidth=.7,
                               linestyle=':', zorder=0)
                ax.set_ylim(-.004, max(.06, ax.get_ylim()[1]))
            ax.set_xlim(0, 1)
            ax.set_xticks([0, .5, 1])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(alpha=.12)
            if row == 0:
                ax.set_title('$' + metric + '(X)$', pad=6)
    fig.supxlabel(r'$p=\mathrm{E}_{\mathrm{MCMC}}[A_R(X)]$', y=.08,
                  fontsize=10)
    handles = [Line2D([], [], color=COLORS[key], linewidth=1.5)
               for key in METHODS]
    fig.legend(handles, [LABELS[key] for key in METHODS], ncol=4,
               loc='lower center', bbox_to_anchor=(.52, .015),
               frameon=False, columnspacing=1.7, handlelength=2.7)
    return save_plot(fig, 'area_exceedance_profiles')


def write_audit(data):
    summaries, profiles, selected = [], [], []
    for country in COUNTRIES:
        case = data[country]
        left, right = HEADLINES[country]
        i, j = case['indices'][left], case['indices'][right]
        for quantity, values in [
                (left, {key: arrays['average'][:, i]
                        for key, arrays in case['arrays'].items()}),
                (right, {key: arrays['average'][:, j]
                         for key, arrays in case['arrays'].items()}),
                (left + '_minus_' + right,
                 {key: arrays['average'][:, i] - arrays['average'][:, j]
                  for key, arrays in case['arrays'].items()})]:
            for key, sample in values.items():
                summary = posterior_summary(sample)
                summary.update(country=country, quantity=quantity, method=key,
                    KS=float(ks_2samp(sample, values['MCMC']).statistic),
                    probability_positive=float(np.mean(sample > 0)))
                summaries.append(summary)

        for region_id in HEADLINES[country]:
            for key in METHODS:
                full = case['profiles'][region_id][key]
                current = full.loc[full.in_central_p_window]
                summary = dict(country=country, region_id=region_id,
                    method=key, plotted_thresholds=len(current),
                    undefined_DS=int((~current.DS_defined).sum()),
                    maximum_absolute_D=float(current.D.abs().max()),
                    minimum_S=float(current.S.min()),
                    maximum_S=float(current.S.max()),
                    lower_tail_above_005=int((current.L > .05).sum()),
                    upper_tail_above_005=int((current.U > .05).sum()))
                profiles.append(summary)
                chosen = full.loc[np.isclose(full.threshold,
                                              THRESHOLDS[country])]
                if len(chosen) != 1:
                    raise ValueError('Selected threshold is not unique')
                item = chosen.iloc[0]
                selected.append(dict(country=country, region_id=region_id,
                    method=key, threshold=float(item.threshold),
                    p=float(item.p), mean=float(item.approximate_mean),
                    q025=float(item.approximate_q025),
                    q975=float(item.approximate_q975), D=float(item.D),
                    S=float(item.S), L=float(item.L), U=float(item.U)))

    paths = []
    for name, rows in [('headline_summaries', summaries),
                       ('headline_profile_ranges', profiles),
                       ('headline_selected_thresholds', selected)]:
        path = AUDIT / (name + '.csv')
        pd.DataFrame(rows).to_csv(path, index=False)
        paths.append(path)
    return paths


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    data, inputs = load_data()
    paths, limits = cdf_figure(data)
    paths += difference_figure(data) + profile_figure(data)
    paths += write_audit(data)
    modules = [Path(__file__), SOURCE / 'plot_results.py',
               SOURCE / 'plot_exceedance_profiles.py']
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        inputs=inputs,
        scripts={str(path.relative_to(ROOT)): file_hash(path)
                 for path in modules},
        outputs={str(path.relative_to(ROOT)): file_hash(path)
                 for path in paths}, regions=HEADLINES,
        cdf_limits=limits, methods=METHODS, text_usetex=True,
        p_window=[.02, .98], p_display=[0, 1],
        p_semantics='Same-threshold MCMC mean A; stable sorted saved p, '
                    'duplicate coordinates retained, no regridding.',
        bands='Pointwise posterior95% quantiles minus same-X MCMC mean; '
              'not MCSEs or simultaneous bands. MCMC uses gray band.',
        profiles='D and S use Eq19; L/U are strict reference tail contents. '
                 'MCMC own strict tails computed from saved draws.',
        moment_scope='B CDFs and quantiles use saved draws. Empirical means '
                     'and SDs in audit CSVs do not assert finite population '
                     'moments. Exceedance fractions are bounded.',
        numerical_scope='Saved integration midpoints, no integration/refits. '
                        'Absolute A integration bounds do not imply uniform '
                        'D/S or strict-tail error bounds near atoms.')
    (AUDIT / 'manifest.json').write_text(json.dumps(
        manifest, indent=2, allow_nan=False) + '\n')
    print('Created3 manuscript figures and headline numeric audits.',
          flush=True)


if __name__ == '__main__':
    main()
