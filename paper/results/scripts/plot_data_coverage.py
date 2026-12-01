"""Plot station locations and annual record lengths from input data only."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd


plt.rcParams['font.family'] = 'serif'


plt.rcParams['text.usetex'] = True


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.paths import target_paths


def save_figure(figure, folder, name):
    for extension in ['png', 'pdf']:
        figure.savefig(folder / f'{name}.{extension}', dpi=220,
                        bbox_inches='tight', facecolor='white')

    plt.close(figure)


def plot_case(dataset):
    paths = target_paths(ROOT, dataset)
    stations = pd.read_csv(paths['stations'])
    column = 'n_years' if dataset == 'France' else 'n_observations'
    lengths = stations[column]
    folder = ROOT / 'results/plots/data_coverage' / dataset
    folder.mkdir(parents=True, exist_ok=True)
    title = ('UK rainfall' if dataset == 'UK' else 'French temperature'
             if dataset == 'France' else 'Canadian snowfall')

    fig, ax = plt.subplots(figsize=(11.5, 5.8), layout='constrained')
    years = np.arange(1, 31)
    counts = lengths.value_counts().reindex(years, fill_value=0)
    bars = ax.bar(years, counts, color='C0', width=.8)
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.set(xlabel='Number of yearly observations per station',
           ylabel='Number of stations', xticks=years,
           ylim=(0, counts.max() * 1.18),
           title=f'{title}: station record lengths (1996–2025)')
    ax.spines[['top', 'right']].set_visible(False)
    save_figure(fig, folder, 'station_record_lengths')

    geometry = json.loads((paths['geometry'] / 'design_geometry.geojson')
                          .read_text())
    fig, ax = plt.subplots(figsize=(10, 9))
    fig.subplots_adjust(left=.03, right=.97, top=.88, bottom=.16)
    points = []
    for feature in geometry['features']:
        if feature['properties'].get('region') != 'land':
            continue

        shape = feature['geometry']
        polygons = shape['coordinates']
        if shape['type'] == 'Polygon':
            polygons = [polygons]

        for polygon in polygons:
            for index, ring in enumerate(polygon):
                xy = np.asarray(ring) / 1000
                points.append(xy)
                ax.add_patch(Polygon(xy, facecolor='#eeeeee' if index == 0
                                      else 'white', edgecolor='#777777',
                                      linewidth=.4))

    short = lengths.lt(10)
    for selected, color, order in [(~short, 'C1', 3), (short, 'C0', 4)]:
        part = stations[selected]
        ax.scatter(part.easting_km, part.northing_km, s=8, color=color,
                   edgecolors='white', linewidths=.1, zorder=order)

    handles = [Line2D([], [], marker='o', linestyle='', color=color,
        label=f'{label} yearly observations ({count:,} stations)')
        for color, label, count in [('C0', r'$<10$', short.sum()),
                                    ('C1', r'$\geq10$', (~short).sum())]]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .035))
    ax.set_aspect('equal')
    ax.autoscale_view()
    ax.margins(.025)
    ax.set_axis_off()
    fig.suptitle(f'{title} stations by record length', fontsize=17, y=.96)
    save_figure(fig, folder, 'station_locations')

    statistics = ROOT / 'results/statistics/data_coverage'
    statistics.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(yearly_observations=years,
                     number_of_stations=counts.to_numpy())).to_csv(
        statistics / f'{dataset}_record_lengths.csv', index=False)
    return dict(dataset=dataset, stations=len(stations),
                yearly_observations=int(lengths.sum()),
                median_years=float(lengths.median()),
                fewer_than_ten=int(short.sum()),
                at_least_ten=int((~short).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', default=[
        'UK', 'France', 'Canada'])
    for name in parser.parse_args().datasets:
        print(json.dumps(plot_case(name)))
