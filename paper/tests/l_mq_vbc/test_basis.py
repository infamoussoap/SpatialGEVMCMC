"""Geometry-only nesting, constant shifts, and spatial basis conditioning."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from package.l_mq_vbc.basis import SpatialBasis, wendland


def mesh_vertices():
    x, y = np.meshgrid(np.linspace(0, 100, 18), np.linspace(0, 300, 26))

    return np.column_stack((x.ravel(), y.ravel()))


def test_nested_ranks_keep_constant_and_shared_prefixes():
    basis = SpatialBasis(mesh_vertices(), max_rank=64)
    for rank in (1, 16, 32, 64):
        values = basis.matrix(rank)
        np.testing.assert_array_equal(values[:, 0], 1)
        np.testing.assert_array_equal(values, basis.matrix(64)[:, :rank])
        np.testing.assert_allclose(values.T @ values / len(values),
                                   np.eye(rank), atol=1e-11)

    assert basis.report['uses_mcmc'] is False
    assert basis.report['nested_prefixes_exact'] is True


def test_constant_shift_survives_sparse_interpolation():
    vertices = mesh_vertices()
    basis = SpatialBasis(vertices, max_rank=16)
    indices = np.array([[0, 1, 18], [30, 31, 48], [400, 401, 418]])
    weights = np.array([[.2, .3, .5], [.25, .25, .5], [.1, .3, .6]])
    rows = np.repeat(np.arange(3), 3)
    B = csr_matrix((weights.ravel(), (rows, indices.ravel())),
                   shape=(3, len(vertices)))

    np.testing.assert_allclose(B @ basis.matrix(1), np.ones((3, 1)),
                               atol=1e-15)
    coefficients = np.zeros(16)
    coefficients[0] = .073
    np.testing.assert_allclose(B @ (basis.matrix(16) @ coefficients), .073,
                               atol=1e-15)


def test_geometry_selection_is_deterministic_under_reordering():
    vertices = mesh_vertices()
    order = np.random.default_rng(0).permutation(len(vertices))
    first = SpatialBasis(vertices, max_rank=32)
    second = SpatialBasis(vertices[order], max_rank=32)

    np.testing.assert_array_equal(first.centers, second.centers)
    np.testing.assert_array_equal(first.widths, second.widths)
    np.testing.assert_allclose(second.matrix(32), first.matrix(32)[order],
                               atol=1e-11)


def test_smaller_construction_spans_same_prefix():
    vertices = mesh_vertices()
    small = SpatialBasis(vertices, max_rank=16)
    large = SpatialBasis(vertices, max_rank=64)

    np.testing.assert_array_equal(small.centers, large.centers[:15])
    np.testing.assert_array_equal(small.widths, large.widths[:15])
    np.testing.assert_allclose(small.matrix(16), large.matrix(16), atol=1e-10)


def test_kernel_is_compact_and_basis_rank_one_is_exact():
    values = wendland(np.array([0.0, .5, 1.0, 2.0]))
    np.testing.assert_allclose(values, [1, .1875, 0, 0])
    basis = SpatialBasis(np.array([[0, 0], [0, 0]]), max_rank=1)
    np.testing.assert_array_equal(basis.matrix(1), np.ones((2, 1)))


@pytest.mark.parametrize('vertices, rank, scale', [
    (np.zeros((4, 3)), 1, None),
    (np.array([[0, 0], [np.nan, 0]]), 1, None),
    (np.zeros((4, 2)), 2, None),
    (np.ones((4, 2)), 1.5, None),
    (np.ones((4, 2)), 1, -1),
])
def test_invalid_geometry_and_rank(vertices, rank, scale):
    with pytest.raises(ValueError):
        SpatialBasis(vertices, max_rank=rank, scale=scale)
