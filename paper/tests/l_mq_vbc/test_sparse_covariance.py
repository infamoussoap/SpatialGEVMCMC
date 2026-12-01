"""Selected inverse and interpolated covariance against dense solves."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
import scipy.sparse as ss

from package.l_mq import CenteredGEV
from package.l_mq.sparse import SparseFactor
from package.l_mq_vbc import SelectedCovariance


def test_selected_inverse_matches_dense_on_sparse_filled_graph():
    n = 16
    Q = ss.diags((np.full(n - 1, -.2), np.full(n, 2.),
                   np.full(n - 1, -.2)), (-1, 0, 1), format='csc')
    factor = SparseFactor(Q)
    selected = SelectedCovariance(factor)
    inverse = np.linalg.inv(Q.toarray())
    lower = factor.L.tocoo()
    rows, columns = factor.order[lower.row], factor.order[lower.col]

    assert_allclose(selected.entries(rows, columns), inverse[rows, columns],
                    rtol=1e-12, atol=1e-14)
    assert_allclose(selected.entries(columns, rows), inverse[columns, rows],
                    rtol=1e-12, atol=1e-14)
    assert selected.storage_bytes < inverse.nbytes

    graph = set(zip(rows, columns)) | set(zip(columns, rows))
    row, column = next((i, j) for i in range(n) for j in range(n)
                       if (i, j) not in graph)
    with pytest.raises(ValueError, match='outside the filled graph'):
        selected.entries([row], [column])


def test_interpolated_covariance_matches_dense_block_projection():
    n = 4
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2 * n, 2 * n))
    H = X @ X.T + np.eye(2 * n)
    inverse = np.linalg.inv(H)
    selected = SelectedCovariance(SparseFactor(ss.csc_matrix(H)))
    ids = np.array([[0, 1, 2], [1, 2, 3], [0, 2, 3]])
    weights = np.array([[.2, .3, .5], [.1, .6, .3], [.4, .2, .4]])
    rows = np.repeat(np.arange(len(ids)), ids.shape[1])
    B = ss.csr_matrix((weights.ravel(), (rows, ids.ravel())),
                       shape=(len(ids), n)).toarray()
    model = SimpleNamespace(ids=ids, weights=weights, n=n)
    actual = CenteredGEV.projected_covariance(model, selected)
    expected = np.empty_like(actual)

    for i in range(2):
        for j in range(2):
            block = inverse[i*n:(i+1)*n, j*n:(j+1)*n]
            expected[:, i, j] = np.diag(B @ block @ B.T)

    assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def test_zero_barycentric_weights_skip_unfilled_covariance_entries():
    n = 3
    active = [0, 2, 3, 5]
    H = np.eye(2 * n)
    H[np.ix_(active, active)] = 2 * np.eye(4) + .2 * np.ones((4, 4))
    selected = SelectedCovariance(SparseFactor(ss.csc_matrix(H)))
    model = SimpleNamespace(n=n, ids=np.array([[0, 1, 2]]),
                             weights=np.array([[.5, 0., .5]]))
    projection = np.zeros((2, 2 * n))
    projection[0, [0, 2]] = .5
    projection[1, [3, 5]] = .5
    expected = projection @ np.linalg.inv(H) @ projection.T

    with pytest.raises(ValueError, match='outside the filled graph'):
        selected.entries([0], [1])

    actual = selected.projected_covariance(model)
    assert_allclose(actual[0], expected, rtol=1e-12, atol=1e-14)
