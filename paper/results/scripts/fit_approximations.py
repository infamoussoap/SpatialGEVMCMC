"""Fit L-MQ and its third-order mean correction in a new local folder."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.paths import inside_root, target_paths
from package._shared.targets import load_target
from package._shared.io import write_json
from package.l_mq import LaplaceGEV
from package.l_mq_tmc import compute_taylor_shift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['UK', 'France', 'Canada'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--method', choices=['all', 'l_mq', 'l_mq_tmc'],
                         default='all')
    args = parser.parse_args()
    case = target_paths(ROOT, args.dataset)['case']
    base = inside_root(args.output) if args.output else case
    mq, tmc = base / 'l_mq', base / 'l_mq_tmc'
    for method, folder in [('l_mq', mq), ('l_mq_tmc', tmc)]:
        if args.method in ['all', method] and folder.exists():
            if any(folder.iterdir()):
                raise FileExistsError(f'Preserve completed results: {folder}')

    model, audit, _ = load_target(args.dataset)
    settings_path = ROOT / 'package/_shared/configurations'
    settings = json.loads(
        (settings_path / f'{case.name}_l_mq.json').read_text())

    if args.method in ['all', 'l_mq']:
        engine = LaplaceGEV(model, **settings['laplace'])
        fit = engine.fit(progress=True)
        covariance = fit.model.projected_covariance(fit.field_factor)
        mq.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(mq / 'baseline_mq.npz',
            field_mean=fit.field_mean, theta_mean=fit.theta_mean,
            theta_covariance=fit.theta_covariance, sensitivity=fit.sensitivity,
            conditional_covariance=covariance)
        write_json(mq / 'input_audit.json', audit)
        write_json(mq / 'baseline_report.json', fit.report)
        write_json(mq / 'configuration.json', settings)
    else:
        from package._shared.targets import load_saved_fit

        if args.output:
            raise ValueError('Use the canonical case for a TMC-only run')

        fit, covariance, _ = load_saved_fit(args.dataset)

    if args.method in ['all', 'l_mq_tmc']:
        shift = compute_taylor_shift(fit.model, fit.theta_mean, fit.field_mean,
                                     covariance, fit.field_factor)
        tmc.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tmc / 'TAYLOR_THIRD.npz',
            field_shift=shift['field_shift'],
            station_shift=shift['station_shift'],
            station_third=shift['station_third'])
        write_json(tmc / 'TAYLOR_THIRD_report.json', shift['report'])


if __name__ == '__main__':
    main()
