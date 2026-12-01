"""Prespecified quadrature and continuation checks without MCMC inputs."""
from pathlib import Path
import time

import numpy as np
import scipy.sparse as sparse

from package._shared.io import write_json

from .adaptive import metrics_pass


SETTINGS = (
    ('quadrature_17', 17, .02, 1., 20.),
    ('quadrature_25', 25, .02, 1., 20.),
    ('exponential_15', 17, .02, 1., 15.),
    ('exponential_25', 17, .02, 1., 25.),
    ('half_width', 17, .01, 1., 20.),
    ('double_width', 17, .04, 1., 20.),
    ('half_penalty', 17, .02, .5, 20.),
    ('double_penalty', 17, .02, 2., 20.))


def numerical_checker(summaries, folder):
    """Create the numerical-reliability gate used by adaptive selection.

    GH17 and GH25 are compared to GH9 and each other. Failed GH17/GH25
    agreement triggers an additional GH33 fit. Continuation changes are
    compared to GH17 with cutoff20, then extremes with each other. The GH9
    baseline must still pass; GH33 cannot replace its objective.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def check(adapter, base, rank):
        started = time.perf_counter()
        results = {'base': base}
        rows, comparisons = [], []
        rank_folder = folder / f'rank_{rank}'
        rank_folder.mkdir(exist_ok=True)

        def fit_setting(name, order, width, penalty, limit):
            case_started = time.perf_counter()
            problem = adapter.make_problem(
                rank, quadrature_order=order, continuation_width=width,
                penalty=penalty, exponential_limit=limit)
            result = problem.fit(initial=base.coefficients,
                                  maxiter=adapter.maxiter,
                                  tolerance=adapter.optimization_tolerance)
            _, _, H = problem.evaluate(result.coefficients, hessian=True)
            if sparse.issparse(H):
                from package.l_mq.sparse import SparseFactor
                minimum = float(SparseFactor(H).diagonal.min())
                minimum_kind = 'minimum_sparse_ldl_pivot'
            else:
                minimum = float(np.linalg.eigvalsh(H)[0])
                minimum_kind = 'minimum_hessian_eigenvalue'

            converged = bool(result.report['converged'] and minimum > 0)
            results[name] = result
            row = dict(setting=name, order=order, width=width,
                       penalty=penalty, exponential_limit=limit,
                       converged=converged, curvature_check=minimum_kind,
                       minimum_curvature_measure=minimum,
                       wall_s=time.perf_counter() - case_started,
                       fit_report=result.report)
            rows.append(row)
            print(f'Numerical rank {rank}, {name}: '
                  f'{row["wall_s"]:.3f} s, converged={converged}', flush=True)
            write_json(rank_folder / 'fits.json', rows)

        for setting in SETTINGS:
            fit_setting(*setting)

        pairs = [('base', 'quadrature_17', 'quadrature'),
                 ('base', 'quadrature_25', 'quadrature'),
                 ('quadrature_17', 'quadrature_25', 'quadrature')]
        pairs += [('quadrature_17', item[0], 'continuation')
                  for item in SETTINGS[2:]]
        pairs += [('exponential_15', 'exponential_25', 'continuation'),
                  ('half_width', 'double_width', 'continuation'),
                  ('half_penalty', 'double_penalty', 'continuation')]
        def compare_settings(first, second, group):
            metrics = summaries.compare(results[first].station_shift,
                                         results[second].station_shift)
            comparisons.append(dict(first=first, second=second, group=group,
                                    metrics=metrics,
                                    passed=metrics_pass(metrics,
                                                        adapter.tolerances)))

        for pair in pairs:
            compare_settings(*pair)

        higher_quadrature = not comparisons[2]['passed']
        if higher_quadrature:
            fit_setting('quadrature_33', 33, .02, 1., 20.)
            compare_settings('quadrature_25', 'quadrature_33', 'quadrature')
            compare_settings('base', 'quadrature_33', 'quadrature')

        converged = all(row['converged'] for row in rows)
        quadrature = all(row['passed'] for row in comparisons
                         if row['group'] == 'quadrature')
        continuation = all(row['passed'] for row in comparisons
                           if row['group'] == 'continuation')
        passed = converged and quadrature and continuation
        status = ('stable' if passed else 'optimization_failed'
                  if not converged else 'sensitive_to_quadrature'
                  if not quadrature else 'sensitive_to_continuation')
        report = dict(passed=passed, status=status, rank=rank,
                      rank_per_field=rank, correction_fields=['mu', 'eta'],
                      quadrature_passed=quadrature,
                      continuation_passed=continuation,
                      optimization_passed=converged, fits=rows,
                      higher_quadrature_triggered=higher_quadrature,
                      comparisons=comparisons,
                      total_s=time.perf_counter() - started,
                      mcmc_used=False)
        np.savez_compressed(
            rank_folder / 'corrections.npz',
            names=np.asarray(list(results)),
            station_shifts=np.array([r.station_shift
                                     for r in results.values()]))
        write_json(rank_folder / 'report.json', report)
        print(f'Numerical rank {rank}: {status}', flush=True)
        return report

    return check
