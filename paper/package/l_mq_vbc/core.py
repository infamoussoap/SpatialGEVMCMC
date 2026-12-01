"""Global, spatial, and nested joint variational mean corrections."""
import time

import numpy as np

from .basis import SpatialBasis
from .sparse_covariance import SelectedCovariance
from .variational import VariationalCorrection


class VBCSpatialGEV:
    """Correct a sparse spatial GEV Laplace fit in low-dimensional spaces.

    Location and log-scale means change jointly. The conditional covariance and
    hyperparameter approximation remain those of the supplied Laplace fit.
    A smooth likelihood continuation makes the Gaussian expectation finite;
    this is a surrogate-objective correction, not an exact supported KL fit.

    Parameters
    ----------
    laplace : package.l_mq.LaplaceGEV
        Existing JAX and sparse FEM Laplace backend.
    fit : package.l_mq.LaplaceResult, optional
        Existing MQ fit. Otherwise use the backend's result or fit it.
    max_rank : int
        Maximum number of nested spatial directions, including the constant.

    References
    ----------
    van Niekerk and Rue, Low-rank Variational Bayes correction to the
    Laplace method, JMLR, 2024. https://jmlr.org/papers/v25/21-1405.html
    """

    def __init__(self, laplace, fit=None, max_rank=64):
        self.laplace = laplace
        self.fit = fit if fit is not None else getattr(laplace, 'result', None)
        self.max_rank = max_rank

        self.basis = None
        self.modal_covariance = None
        self.modal_fits = {}
        self.nested_result = None

    def prepare(self, progress=True):
        if self.fit is None:
            self.fit = self.laplace.fit(progress=progress)

        if self.basis is None:
            vertices = self.laplace.model.source.mesh.vertices
            self.basis = SpatialBasis(vertices, max_rank=self.max_rank)

        if self.modal_covariance is None:
            selected = SelectedCovariance(self.fit.field_factor)
            self.modal_covariance = selected.projected_covariance(
                self.laplace.model)

        return self

    def fit_global(self, **options):
        """Fit one constant shift per field, starting from zero."""
        return self.fit_spatial(rank=1, **options)

    def fit_spatial(self, rank=32, initial=None, **options):
        """Fit a fixed modal correction in a geometry-defined basis.

        Parameters
        ----------
        rank : int
            Spatial basis directions per field, including the constant.
        initial : (2 * rank,) np.ndarray, optional
            Location then log-scale coefficients; default is zero.
        **options : dict
            VariationalCorrection quadrature and continuation settings.

        Returns
        -------
        result : CorrectionResult
            Fitted coefficients, nodal/station shifts and optimization audit.
        """
        self.prepare()
        problem = VariationalCorrection(
            self.laplace.model, self.fit.theta_mean, self.fit.field_mean,
            self.modal_covariance, self.basis.matrix(rank), **options)
        result = problem.fit(initial=initial)
        if not result.report['converged']:
            raise RuntimeError('Modal VBC optimization did not converge: '
                               + str(result.report))

        self.modal_fits[rank] = result
        return result

    def fit_nested(self, nodes, modes, covariances, weights, rank=32,
                   initial=None, progress=True, **options):
        """Fit node-specific shifts while preserving all supplied weights.

        Parameters
        ----------
        nodes : (K, 5) np.ndarray
            Hyperparameter configurations in the original importance run.
        modes : (K, 2*M) np.ndarray
            Corresponding conditional field modes.
        covariances : (K, N, 2, 2) np.ndarray
            Conditional station predictor covariances, possibly memory mapped.
        weights : (K,) np.ndarray
            Existing Laplace weights. Only their common normalization changes.
        rank : int
            Number of geometry-defined correction directions.
        initial : (2 * rank,) np.ndarray, optional
            Common joint warm start, normally the modal spatial correction.
        progress : bool
            Print periodic progress with elapsed wall time.
        **options : dict
            Shared quadrature and continuation settings.

        Returns
        -------
        result : dict
            Fixed weights, coefficients, shifts, convergence reports and time.
        """
        self.prepare(progress=progress)
        nodes, modes = np.asarray(nodes), np.asarray(modes)
        weights = np.asarray(weights, dtype=float)
        if nodes.ndim != 2 or nodes.shape[1] != 5:
            raise ValueError('nodes must have shape (K, 5)')
        count = len(nodes)
        if modes.shape != (count, len(self.fit.field_mean)):
            raise ValueError('modes do not match the hyperparameter nodes')
        if weights.shape != (count,) or not np.isfinite(weights).all():
            raise ValueError('weights must have one finite value per node')
        if np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError('weights must be nonnegative with positive sum')
        if len(covariances) != count:
            raise ValueError('covariances must have one block per node')

        started = time.perf_counter()
        basis = self.basis.matrix(rank)
        coefficients = np.empty((count, 2 * rank))
        field_shifts = np.empty((count, 2 * self.laplace.model.n))
        station_shifts = np.empty((count, len(self.modal_covariance), 2))
        reports = []
        last_print = started

        for index, theta in enumerate(nodes):
            problem = VariationalCorrection(
                self.laplace.model, theta, modes[index], covariances[index],
                basis, **options)
            result = problem.fit(initial=initial)
            if not result.report['converged']:
                raise RuntimeError(f'VBC node {index} did not converge: '
                                   + str(result.report))

            coefficients[index] = result.coefficients
            field_shifts[index] = result.shift
            station_shifts[index] = result.station_shift
            reports.append(dict(result.report, node=index))

            now = time.perf_counter()
            if progress and (index == 0 or index + 1 == count
                             or now - last_print >= 15):
                print(f'VBC nested correction {index + 1}/{count}: '
                      f'{now - started:.1f} s elapsed', flush=True)
                last_print = now

        self.nested_result = dict(
            nodes=nodes, weights=weights / weights.sum(), rank=rank,
            rank_per_field=rank, optimization_dimension=2 * rank,
            coefficients=coefficients, field_shifts=field_shifts,
            station_shifts=station_shifts, reports=reports,
            fit_s=time.perf_counter() - started)
        return self.nested_result
