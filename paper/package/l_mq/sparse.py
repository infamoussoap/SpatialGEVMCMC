"""Sparse symmetric LDL factors and exact selected inverse entries."""
import numpy as np
from numba import njit
import scipy.sparse as ss
from scipy.sparse.linalg import splu, spsolve_triangular


@njit(cache=True)
def selected_inverse(indptr, indices, values, diagonal):
    """Takahashi recursion on the filled graph of a unit lower LDL factor."""
    n = len(diagonal)
    inverse = np.zeros((n, n))
    for i in range(n - 1, -1, -1):
        first, last = indptr[i], indptr[i + 1]
        for a in range(first, last):
            j = indices[a]
            if j <= i:
                continue
            value = 0.0
            for b in range(first, last):
                k = indices[b]
                if k > i:
                    value -= values[b] * inverse[k, j]
            inverse[i, j] = inverse[j, i] = value
        value = 1 / diagonal[i]
        for a in range(first, last):
            j = indices[a]
            if j > i:
                value -= values[a] * inverse[i, j]
        inverse[i, i] = value
    return inverse


class SparseFactor:
    """Positive sparse LDL factor using SuperLU's symmetric ordering.

    No diagonal regularization or pivoting is applied. Positive pivots,
    identical row/column permutations, and the LDL reconstruction are checked.
    Selected covariance entries are exact on the filled factor graph; other
    entries must be obtained by solve(), not by interpreting stored zeros.
    Dense storage is used for the selected-inverse recursion, but neither a
    dense factorization nor a full inverse is computed.
    """

    def __init__(self, matrix):
        self.matrix = ss.csc_matrix(matrix)
        try:
            self.lu = splu(self.matrix, permc_spec='MMD_AT_PLUS_A',
                           diag_pivot_thresh=0,
                           options={'SymmetricMode': True})
        except RuntimeError as error:
            raise np.linalg.LinAlgError(str(error)) from error
        self.L = self.lu.L.tocsc()
        self.diagonal = self.lu.U.diagonal()
        self.order = np.argsort(self.lu.perm_c)
        self.inverse_order = self.lu.perm_c
        self._selected = None

        if (not np.array_equal(self.lu.perm_r, self.lu.perm_c)
                or np.any(self.diagonal <= 0)
                or not np.isfinite(self.diagonal).all()):
            raise np.linalg.LinAlgError('Precision is not positive definite')
        residual = (self.matrix[self.order][:, self.order]
                    - self.L @ ss.diags(self.diagonal) @ self.L.T)
        scale = max(np.max(abs(self.matrix.data)), np.finfo(float).tiny)
        self.factor_error = (0.0 if not residual.nnz else
                             float(np.max(abs(residual.data)) / scale))
        if self.factor_error > 1e-8:
            raise np.linalg.LinAlgError('Sparse LDL reconstruction failed')
        self.logdet = float(np.log(self.diagonal).sum())

    def solve(self, rhs):
        return self.lu.solve(np.asarray(rhs, dtype=float))

    def entries(self, rows, columns):
        """Covariance entries on the filled graph, in original coordinates."""
        if self._selected is None:
            self._selected = selected_inverse(
                self.L.indptr, self.L.indices, self.L.data, self.diagonal)
        return self._selected[self.inverse_order[rows],
                              self.inverse_order[columns]]

    def trace_product(self, matrix):
        matrix = ss.coo_matrix(matrix)
        return float(np.dot(self.entries(matrix.col, matrix.row), matrix.data))

    def sample(self, rng, draws):
        noise = rng.normal(size=(len(self.diagonal), draws))
        noise /= np.sqrt(self.diagonal)[:, None]
        ordered = spsolve_triangular(self.L.T.tocsr(), noise, lower=False,
                                    unit_diagonal=True)
        result = np.empty_like(ordered)
        result[self.order] = ordered
        return result.T
