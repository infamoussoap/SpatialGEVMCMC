"""Summarize measured runtimes from the matching completed country fits."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
COUNTRIES = ['UK', 'France', 'Canada']


def read_json(path):
    return json.loads(path.read_text())


def correction_cost(folder):
    report = read_json(folder / 'report.json')
    if not report['converged']:
        raise ValueError('Cannot summarize an unconverged fit: ' + str(folder))
    return report['setup_s'] + report['optimization_s']


def summarize(country):
    case = ROOT / 'results' / country
    folder = ROOT / 'vbc_comparison' / country
    mq = read_json(case / 'l_mq/baseline_report.json')
    tmc = read_json(case / 'l_mq_tmc/TAYLOR_THIRD_report.json')
    vbc = read_json(folder / 'report.json')
    settings = read_json(folder / 'configuration.json')
    metadata = read_json(case / 'mcmc/posterior/metadata.json')
    if not (mq['model_fingerprint'] == vbc['model_fingerprint']
            == metadata['model_fingerprint']):
        raise ValueError('Runtime sources target different models')
    orders = settings['quadrature_orders']
    first = folder / 'quadrature' / f'order_{orders[0]}'
    paths = [first / name for name in ['zero', 'tmc']]
    paths += [folder / 'quadrature' / f'order_{order}'
              for order in orders[1:]]
    core = sum(correction_cost(path) for path in paths)
    mcmc = read_json(case / 'mcmc/summary.json')
    return dict(dataset=country, shared_l_mq_fit_s=mq['fit_s'],
        tmc_incremental_s=tmc['fit_s'],
        vbc_zero_start_gh17_s=correction_cost(first / 'zero'),
        vbc_two_starts_and_gh17_25_33_s=core,
        vbc_including_continuation_checks_and_target_reload_s=vbc[
            'total_fit_and_checks_s'],
        mcmc_sampler_total_s=mcmc['timing']['sampler_total_s'],
        vbc_protocol_over_tmc=core / tmc['fit_s'])


def main():
    rows = [summarize(country) for country in COUNTRIES]
    folder = ROOT / 'vbc_comparison'
    with (folder / 'runtime_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    scope = dict(
        vbc_core='Both first-order initializations plus prescribed '
                 'higher-order refinements; setup and optimization',
        vbc_full='Fit runner including target reload and continuation checks',
        excluded='Shared Laplace preparation, posterior assessment and '
                 'subsequent conditional-support diagnostics',
        comparison='Recorded workflow costs; correction tasks differ')
    (folder / 'runtime_scope.json').write_text(
        json.dumps(scope, indent=2) + '\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
