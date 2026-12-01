"""Nested geometry-based directions shared by both spatial mean fields."""
import numpy as np


def wendland(values):
    """Compact C2 radial kernel with support radius one."""
    positive = np.maximum(1 - values, 0)

    return positive ** 4 * (1 + 4 * values)


class SpatialBasis:
    """Nested smooth spatial directions including an exact constant.

    Centers are chosen by deterministic farthest-point sampling of mesh
    geometry. Compact Wendland functions are orthogonalized using only
    small Gram matrices. This supplies increasing correction spaces without
    using observations or MCMC reference values to select their directions.

    Parameters
    ----------
    vertices : (m, 2) np.ndarray
        FEM vertex coordinates in the model's physical coordinate units.
    max_rank : int
        Maximum number of directions, including the constant direction.
    scale : float, optional
        Common radial support radius. By default each center uses 1.5 times
        its distance from the preceding centers; the first uses 1.5 times
        its maximum distance from the mesh vertices.
    """

    def __init__(self, vertices, max_rank=64, scale=None):
        vertices = np.asarray(vertices, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or not len(vertices):
            raise ValueError('vertices must have shape (m, 2), with m > 0')
        if not np.isfinite(vertices).all():
            raise ValueError('Mesh coordinates must be finite')
        if int(max_rank) != max_rank or max_rank < 1:
            raise ValueError('max_rank must be a positive integer')
        if scale is not None and (not np.isfinite(scale) or scale <= 0):
            raise ValueError('scale must be positive and finite')

        unique = np.unique(vertices, axis=0)
        max_rank = int(max_rank)
        if max_rank > len(unique):
            raise ValueError('max_rank exceeds the unique vertex count')

        self.vertices = vertices.copy()
        self.max_rank = max_rank
        self.scale = scale

        self.centers = None
        self.widths = None
        self.values = None
        self.report = None

        centers, widths = self._select_centers(unique)
        raw = np.ones((len(vertices), max_rank))
        for j, (center, width) in enumerate(zip(centers, widths), 1):
            distance = np.linalg.norm(vertices - center, axis=1)
            raw[:, j] = wendland(distance / width)

        gram = raw.T @ raw / len(vertices)
        eigenvalues = np.linalg.eigvalsh(gram)
        condition = float(np.linalg.cond(gram))
        values = raw
        for _ in range(2):
            gram = values.T @ values / len(vertices)
            try:
                factor = np.linalg.cholesky((gram + gram.T) / 2)
            except np.linalg.LinAlgError as error:
                raise ValueError('Spatial directions are linearly dependent; '
                                 'choose a different scale') from error

            transform = np.linalg.solve(factor, np.eye(max_rank)).T
            values = values @ transform
            values[:, 0] = 1

        self.centers = centers
        self.widths = widths
        self.values = values
        self.report = dict(
            construction='constant plus nested compact Wendland C2 kernels',
            center_selection='deterministic farthest-point mesh geometry',
            max_rank=max_rank, vertices=len(vertices),
            unique_vertices=len(unique), centers=centers.tolist(),
            support_radii=widths.tolist(),
            raw_gram_minimum_eigenvalue=float(eigenvalues[0]),
            raw_gram_condition=condition,
            normalized_gram_maximum_error=float(np.max(abs(
                values.T @ values / len(vertices) - np.eye(max_rank)))),
            normalization='two Cholesky passes on rank-by-rank Gram matrices',
            constant_direction_exact=True, nested_prefixes_exact=True,
            uses_mcmc=False)

    def _select_centers(self, unique):
        count = self.max_rank - 1
        centers = np.empty((count, 2))
        widths = np.empty(count)
        if not count:
            return centers, widths

        centroid = unique.mean(axis=0)
        selected = int(np.argmin(np.sum((unique - centroid) ** 2, axis=1)))
        nearest = np.full(len(unique), np.inf)
        for j in range(count):
            center = unique[selected]
            squared_distance = np.sum((unique - center) ** 2, axis=1)
            separation = (np.sqrt(squared_distance.max()) if j == 0
                          else np.sqrt(nearest[selected]))
            centers[j] = center
            widths[j] = self.scale if self.scale is not None else (
                1.5 * separation)

            nearest = np.minimum(nearest, squared_distance)
            selected = int(np.argmax(nearest))

        return centers, widths

    def matrix(self, rank):
        """Return the first rank directions, beginning with exact ones."""
        if int(rank) != rank or not 1 <= rank <= self.max_rank:
            raise ValueError('rank must lie between 1 and max_rank')

        return self.values[:, :int(rank)].copy()
