"""Summarize every scalar regional law and produce the appendix table."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REGIONAL = HERE.with_name('regional_area_experiments')
os.environ.setdefault('MPLCONFIGDIR', str(HERE / 'cache/matplotlib'))
sys.path.insert(0, str(REGIONAL))

from assess_results import diagnostic_rows
from plot_results import (COLORS, LABELS, METHODS, STYLES, file_hash,
                          read_json, tex_escape)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

plt.rcParams['text.usetex'] = True
COUNTRIES = ['UK', 'France', 'Canada']
REGION_COUNTS = dict(UK=4, France=13, Canada=6)
UNITS = dict(UK='mm', France='degrees Celsius', Canada='cm')
TEX_UNITS = dict(UK='mm', France=r'$^{\circ}$C', Canada='cm')


def load_country(country):
    folder = REGIONAL / 'outputs/UK' if country == 'UK' else (
        HERE / 'outputs' / country)
    complete = read_json(folder / 'complete.json')
    if not complete['complete']:
        raise ValueError('Scalar output is incomplete: ' + country)
    regions = read_json(folder / 'regions.json')
    if len(regions) != REGION_COUNTS[country]:
        raise ValueError('Incomplete regional partition: ' + country)
    summary_path = ROOT / 'results' / country / 'mcmc/summary.json'
    summary = read_json(summary_path)
    chains, retained = summary['chains'], summary['samples_per_chain']
    assert chains == 5
    arrays = {}
    for method in METHODS:
        path = folder / method / 'area_average.npy'
        values = np.load(path, mmap_mode='r')
        expected = chains * retained if method == 'MCMC' else 20000
        assert values.shape == (expected, len(regions))
        assert np.isfinite(values).all()
        assert complete['next_draw'][method] == expected
        if 'area_average_sha256' in complete:
            assert complete['area_average_sha256'][method] == file_hash(path)
        arrays[method] = values
    return folder, regions, arrays, chains, retained


def assess_country(country):
    folder, regions, arrays, chains, retained = load_country(country)
    reference = arrays['MCMC']
    labels = [dict(country=country, functional='area_average',
        quantity_id='average:' + row['region_id'],
        region_id=row['region_id'], region=row['region'], unit=UNITS[country])
        for row in regions]
    diagnostics = diagnostic_rows(reference, labels, chains, retained)
    summaries = []
    for j, label in enumerate(labels):
        q25, rmedian, q75 = np.quantile(reference[:, j], [.25, .5, .75],
                                         method='inverted_cdf')
        for method in METHODS:
            sample = arrays[method][:, j]
            low, median, high = np.quantile(sample, [.025, .5, .975],
                                             method='inverted_cdf')
            K = 0. if method == 'MCMC' else float(ks_2samp(sample,
                reference[:, j], method='asymp').statistic)
            summaries.append(dict(label, method=method, draws=len(sample),
                q025=float(low), median=float(median), q975=float(high),
                K=K, reference_median=float(rmedian),
                reference_IQR=float(q75 - q25),
                IQR_normalized_median_error=float((median - rmedian)
                    / (q75 - q25)) if q75 > q25 else np.nan,
                MCMC_functional_screen_passed=diagnostics[j]['passed']))
    paths = [folder / 'complete.json', folder / 'regions.json']
    paths += [folder / 'configuration.json',
              ROOT / 'results' / country / 'mcmc/summary.json']
    paths += [folder / method / 'area_average.npy' for method in METHODS]
    return regions, arrays, summaries, diagnostics, paths


def plot_country(country, regions, arrays):
    folder = HERE / 'figures'
    folder.mkdir(exist_ok=True)
    if country == 'UK':
        paths = []
        for suffix in ['pdf', 'png']:
            source = REGIONAL / 'figures' / ('UK_area_average_cdfs.' + suffix)
            target = folder / ('UK_scalar_cdfs.' + suffix)
            shutil.copy2(source, target)
            paths.append(target)
        return paths
    columns = 3
    rows = (len(regions) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(14., 3.2 * rows),
                              squeeze=False, sharey=True)
    for index, region in enumerate(regions):
        ax = axes.flat[index]
        limits = []
        for method in METHODS:
            values = np.sort(arrays[method][:, index])
            p = np.arange(1, len(values) + 1) / len(values)
            ax.step(values, p, where='post', color=COLORS[method],
                linestyle=STYLES[method], linewidth=1.2,
                label=LABELS[method], rasterized=True)
            limits.extend(np.quantile(values, [.001, .999],
                                      method='inverted_cdf'))
        span = max(limits) - min(limits)
        ax.set_xlim(min(limits) - .035 * span, max(limits) + .035 * span)
        ax.set_ylim(0, 1)
        ax.set_title(tex_escape(region['region']), fontsize=10)
        ax.grid(alpha=.15)
        if index % columns == 0:
            ax.set_ylabel('Posterior CDF')
    for ax in list(axes.flat)[len(regions):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    height = fig.get_size_inches()[1]
    fig.suptitle(country + ': full-partition area-averaged 100-year '
                   'return levels', y=.995, fontsize=14)
    fig.legend(handles, labels, loc='lower center', ncol=4,
                bbox_to_anchor=(.5, .35 / height), frameon=False)
    fig.supxlabel('Area-averaged return level (' + TEX_UNITS[country] + ')',
                    y=.7 / height)
    fig.text(.5, .02 / height,
        'All retained draws define each CDF; displayed limits '
        r'span the method-specific 0.1--99.9\% quantiles.',
        ha='center', va='bottom', fontsize=9)
    fig.tight_layout(rect=(0, 1.12 / height, 1, .965), h_pad=1.2, w_pad=1.2)
    paths = [folder / f'{country}_scalar_cdfs.{suffix}'
             for suffix in ['pdf', 'png']]
    for path in paths:
        fig.savefig(path, bbox_inches='tight', dpi=160)
    plt.close(fig)
    return paths


def make_latex(frame):
    lines = [r'\begin{table}[tp]', r'\centering', r'\small',
        r'\caption{Area-averaged local 100-year return levels for the full '
        r'regional partitions on the documented mapped-land domains '
        r'(Appendix~\ref{app:area-numerics}). MCMC entries are posterior '
        r'medians '
        r'and central 95\% credible intervals. $K$ is the empirical '
        r'maximum CDF discrepancy from MCMC, using all retained draws.}',
        r'\label{tab:regions}',
        r'\begin{tabular}{lrrrr}', r'\toprule',
        r'Region & MCMC median [95\% CrI] & $K_{\mathrm{L\text{-}MQ}}$ '
        r'& $K_{\mathrm{TMC}}$ & $K_{\mathrm{VBC}}$ \\', r'\midrule']
    flagged = False
    for country in COUNTRIES:
        lines += [r'\multicolumn{5}{l}{\textbf{' + country + ' ('
                    + TEX_UNITS[country] + r')}} \\']
        current = frame[frame.country == country]
        for region in current.region_id.drop_duplicates():
            rows = current[current.region_id == region].set_index('method')
            ref = rows.loc['MCMC']
            name = tex_escape(ref['region'])
            if not ref['MCMC_functional_screen_passed']:
                flagged = True
                name += r'$^{\dagger}$'
            interval = f"{ref['median']:.2f} [{ref['q025']:.2f}, "
            interval += f"{ref['q975']:.2f}]"
            values = [f"{rows.loc[method, 'K']:.3f}" for method in METHODS[1:]]
            lines += [' & '.join([name, interval] + values) + r' \\']
        lines += [r'\midrule']
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}']
    if flagged:
        lines += [r'\par\smallskip\footnotesize $^{\dagger}$The regional '
            r'MCMC functional did not pass all additional rank-R-hat/ESS '
            r'screens; estimates are retained and no sampling was extended.']
    lines += [r'\end{table}']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper-table', type=Path)
    args = parser.parse_args()
    summaries, diagnostics, inputs, figures = [], [], [], []
    for country in COUNTRIES:
        regions, arrays, rows, checks, paths = assess_country(country)
        summaries += rows
        diagnostics += checks
        inputs += paths
        figures += plot_country(country, regions, arrays)
    frame = pd.DataFrame(summaries)
    assert len(frame) == 23 * 4
    summary_path = HERE / 'scalar_summary.csv'
    diagnostic_path = HERE / 'scalar_diagnostics.csv'
    frame.to_csv(summary_path, index=False)
    pd.DataFrame(diagnostics).to_csv(diagnostic_path, index=False)
    text = make_latex(frame)
    table = HERE / 'appendix_scalar_summary.tex'
    table.write_text(text)
    if args.paper_table is not None:
        args.paper_table.parent.mkdir(parents=True, exist_ok=True)
        args.paper_table.write_text(text)
    outputs = [summary_path, diagnostic_path, table] + figures
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        countries=REGION_COUNTS, distinct_regions=23, methods=METHODS,
        all_rows_finite=True, CDF_display_probability_limits=[0, 1],
        no_new_MCMC=True, no_exceedance_curves_recomputed=True,
        moment_scope='Medians/credible quantiles and empirical CDFs are '
            'primary. Diagnostic means/SD/mean MCSE are finite-run summaries; '
            'finite population moments are not assumed.',
        failed_regional_functionals=[row['quantity_id'] for row in diagnostics
                                    if not row['passed']],
        inputs={str(path.relative_to(ROOT)): file_hash(path)
                for path in inputs},
        outputs={str(path.relative_to(HERE)): file_hash(path)
                 for path in outputs}, source_sha256=file_hash(Path(__file__)))
    (HERE / 'scalar_summary_provenance.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
