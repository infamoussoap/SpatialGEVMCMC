"""Resolve all experiment inputs relative to this copied project."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CASES = dict(uk='UK', france='France', canada='Canada')


def normalize_dataset(dataset):
    aliases = {value: key for key, value in CASES.items()}
    name = aliases.get(dataset, dataset)
    if name not in CASES:
        raise ValueError(f'Unknown dataset: {dataset}')

    return name


def inside_root(path):
    path = Path(path)
    resolved = (path if path.is_absolute() else ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError('The requested path must be inside this project')

    return resolved


def target_paths(root, dataset):
    root = inside_root(root)
    dataset = normalize_dataset(dataset)
    case = root / 'results' / CASES[dataset]
    geometry = root / 'mesh'
    clean = root / 'data/clean_data'
    if dataset == 'uk':
        geometry /= 'UK'
        clean /= 'UK/annual_maxima.csv'
    elif dataset == 'france':
        geometry /= 'France'
        clean /= 'France/annual_maxima.csv'
    else:
        geometry /= 'Canada'
        clean /= 'Canada/annual_maxima.csv'

    return dict(root=root, case=case, geometry=geometry,
                mesh=geometry / 'mesh.npz', stations=geometry / 'stations.csv',
                source_csv=clean, mcmc=case / 'mcmc',
                posterior=case / 'mcmc/posterior',
                spatialgev=case / 'l_mq')


def dataset_paths(root, dataset):
    case = target_paths(root, dataset)['case']
    return dict(folder=case / 'comparison', final=case / 'l_mq',
                source=case / 'mcmc/derived', inputs=case / 'l_mq_tmc')
