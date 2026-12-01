"""Selected conditional covariance on the sparse LDL filled graph."""
from numba import njit
import numpy as np


@njit(cache=True)
def lower_entry(indptr, indices, row, column):
    if row < column:
        row, column = column, row

    first, stop = indptr[column], indptr[column + 1]
    while first < stop:
        middle = (first + stop) // 2
        value = indices[middle]
        if value < row:
            first = middle + 1
        else:
            stop = middle

    if first < indptr[column + 1] and indices[first] == row:
        return first

    return -1


@njit(cache=True)
def selected_inverse_values(indptr, indices, values, diagonal):
    """Takahashi recursion, retaining only the lower filled graph."""
    selected = np.zeros_like(values)
    n = len(diagonal)
    active = np.zeros(n, dtype=np.bool_)
    weights = np.zeros(n)
    products = np.zeros(n)
    for i in range(n - 1, -1, -1):
        first, stop = indptr[i], indptr[i + 1]
        diagonal_position = lower_entry(indptr, indices, i, i)
        if diagonal_position < 0:
            raise ValueError('LDL factor is missing a diagonal entry')

        for a in range(first, stop):
            j = indices[a]
            if j > i:
                active[j] = True
                weights[j] = values[a]
                products[j] = 0.0

        pairs = 0
        neighbors = stop - diagonal_position - 1
        last_neighbor = indices[stop - 1]
        for a in range(diagonal_position + 1, stop):
            j = indices[a]
            for b in range(indptr[j], indptr[j + 1]):
                k = indices[b]
                if k > last_neighbor:
                    break
                if not active[k]:
                    continue

                value = selected[b]
                products[j] += weights[k] * value
                if k != j:
                    products[k] += weights[j] * value

                pairs += 1

        if pairs != neighbors * (neighbors + 1) // 2:
            raise ValueError('LDL pattern is missing a filled entry')

        value = 1 / diagonal[i]
        for a in range(diagonal_position + 1, stop):
            j = indices[a]
            selected[a] = -products[j]
            value -= values[a] * selected[a]
            active[j] = False

        selected[diagonal_position] = value

    return selected


@njit(cache=True)
def selected_entries(indptr, indices, values, rows, columns):
    result = np.empty(len(rows), dtype=values.dtype)
    for i in range(len(rows)):
        position = lower_entry(indptr, indices, rows[i], columns[i])
        if position < 0:
            raise ValueError('Covariance query lies outside the filled graph')

        result[i] = values[position]

    return result


class SelectedCovariance:
    """Selected inverse entries using O(nnz(L)) storage.

    The Takahashi recursion evaluates the inverse on a unit lower LDL
    factor's filled graph. Entries outside that graph require a solve and
    raise an error here, rather than being interpreted as zeros. This
    wrapper is compatible with CenteredGEV.projected_covariance.

    Parameters
    ----------
    factor : package.l_mq.sparse.SparseFactor
        Positive precision factor exposing L, diagonal, and inverse_order.
    """

    def __init__(self, factor):
        lower = factor.L.tocsc(copy=True)
        lower.sort_indices()
        diagonal = np.asarray(factor.diagonal)
        if (lower.shape != (len(diagonal), len(diagonal))
                or not np.isfinite(diagonal).all()
                or np.any(diagonal <= 0)):
            raise ValueError('A positive finite LDL factor is required')

        self.dimension = len(diagonal)
        self.indptr = lower.indptr.copy()
        self.indices = lower.indices.copy()
        self.inverse_order = np.asarray(factor.inverse_order).copy()

        self.values = selected_inverse_values(
            self.indptr, self.indices, lower.data, diagonal)

    @property
    def storage_bytes(self):
        return sum(array.nbytes for array in (self.indptr, self.indices,
                                              self.inverse_order,
                                              self.values))

    def entries(self, rows, columns):
        """Return broadcast selected entries in the original coordinates."""
        rows, columns = np.broadcast_arrays(rows, columns)
        if (not np.issubdtype(rows.dtype, np.integer)
                or not np.issubdtype(columns.dtype, np.integer)):
            raise ValueError('Covariance indices must be integers')
        if (np.any(rows < 0) or np.any(rows >= self.dimension)
                or np.any(columns < 0)
                or np.any(columns >= self.dimension)):
            raise IndexError('Covariance index is out of bounds')

        shape = rows.shape
        ordered_rows = self.inverse_order[rows.ravel()]
        ordered_columns = self.inverse_order[columns.ravel()]
        result = selected_entries(self.indptr, self.indices, self.values,
                                   ordered_rows, ordered_columns)

        return result.reshape(shape)

    def projected_covariance(self, model):
        """Project covariance without querying zero interpolation weights.

        A station on a triangle edge can have an exactly zero barycentric
        weight. Its unused covariance entries need not belong to the filled
        precision graph and must be omitted before selected-entry queries.

        Parameters
        ----------
        model : package.l_mq.CenteredGEV
            Station interpolation indices and barycentric weights.

        Returns
        -------
        covariance : (N, 2, 2) np.ndarray
            Conditional location/log-scale covariance at N stations.
        """
        ids, weights = model.ids, model.weights
        products = weights[:, :, None] * weights[:, None, :]
        rows = np.broadcast_to(ids[:, :, None], products.shape)
        columns = np.broadcast_to(ids[:, None, :], products.shape)
        active = products != 0
        covariance = np.empty((len(ids), 2, 2))

        for i in range(2):
            for j in range(2):
                values = np.zeros_like(products)
                values[active] = self.entries(rows[active] + i * model.n,
                                              columns[active] + j * model.n)
                covariance[:, i, j] = np.sum(products * values, axis=(1, 2))

        return covariance
