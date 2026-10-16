"""Local input and output locations for the complete experiment bundle."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ('UK', 'Canada')


def case_folder(dataset, method):
    if dataset not in DATASETS or method not in ('MCMC', 'SpatialGEV'):
        raise ValueError('Use UK/Canada and MCMC/SpatialGEV')
    return ROOT / f'{dataset}_{method}'


def mcmc_case(dataset):
    return case_folder(dataset, 'MCMC')


def laplace_case(dataset):
    return case_folder(dataset, 'SpatialGEV')


def dataset_name(case):
    return Path(case).name.split('_', 1)[0]
