"""Fixed, user-supplied triangular P1 FEM meshes; no refinement hierarchy."""
from pathlib import Path
import numpy as np
import scipy.sparse as ss
from .config import _Immutable


class Interpolation(_Immutable):
    """Mesh vertex indices and P1 weights at fixed prediction locations."""

    def __init__(self, vertices, weights, n_vertices):
        self.vertices = vertices
        self.weights = weights
        self.n_vertices = n_vertices
        self._sealed = True

    def matrix(self):
        rows = np.repeat(np.arange(len(self.weights)), 3)
        return ss.csr_matrix(
            (self.weights.ravel(), (rows, self.vertices.ravel())),
            shape=(len(self.weights), self.n_vertices))

    def apply(self, nodal_values):
        values = np.asarray(nodal_values)
        if values.shape[-1] != self.n_vertices:
            raise ValueError(
                "Last nodal_values axis must have n_vertices entries")
        return np.sum(values[..., self.vertices] * self.weights, axis=-1)


class TriMesh:
    """A conforming fixed triangulation in Cartesian coordinates.

    Connectivity is used exactly as supplied (apart from reversing clockwise
    triangles). No Delaunay replacement, snapping, coordinate rescaling, or
    extrapolation is performed. Nonconvex boundaries and holes are respected.
    The caller must supply a nonoverlapping conforming triangulation.

    Parameters
    ----------
    vertices : (M, 2) np.ndarray
        Cartesian coordinates for M distinct mesh vertices.
    triangles : (K, 3) np.ndarray
        Integer, zero-based vertex indices for K nonoverlapping triangles.
    """

    def __init__(self, vertices, triangles):
        v = np.array(vertices, dtype=float, copy=True)
        t0 = np.asarray(triangles)
        if v.ndim != 2 or v.shape[1] != 2 or len(
                v) < 3 or not np.isfinite(v).all():
            raise ValueError("vertices must be finite with shape (M,2), M>=3")
        if t0.ndim != 2 or t0.shape[1] != 3 or not len(t0):
            raise ValueError("triangles must have nonempty shape (K,3)")
        if not np.issubdtype(t0.dtype, np.integer):
            raise ValueError("Triangle indices must be integers")
        t = np.array(t0, dtype=np.int64, copy=True)
        if t.min() < 0 or t.max() >= len(v):
            raise ValueError(
                "Triangle indices are out of bounds (use zero-based indexing)")
        if len(np.unique(v, axis=0)) != len(v):
            raise ValueError("Duplicate mesh vertices")
        if np.any(np.diff(np.sort(t, axis=1), axis=1) == 0):
            raise ValueError("A triangle repeats a vertex")
        if len(np.unique(np.sort(t, axis=1), axis=0)) != len(t):
            raise ValueError("Duplicate triangles")
        if len(np.unique(t)) != len(v):
            raise ValueError(
                "Isolated/unused vertices would give a singular lumped mass")
        p = v[t]
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        scale = np.sum(a * a, axis=1) + np.sum(b * b, axis=1)
        if np.any(abs(det) <= 1e-14 * scale):
            raise ValueError("Degenerate or numerically singular triangle")
        neg = det < 0
        t[neg] = t[neg][:, [0, 2, 1]]
        edges = np.sort(
            np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        if np.any(counts > 2):
            raise ValueError(
                "Nonmanifold edge shared by more than two triangles")
        v.setflags(write=False)
        t.setflags(write=False)
        self.vertices, self.triangles = v, t
        self.n_vertices = len(v)
        p = v[t]
        self._origin = p[:, 0]
        self._inverse = np.linalg.inv(
            np.stack((p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=-1))

    def interpolation(self, points, *, tolerance=1e-10, chunk_size=128):
        """P1 interpolation on the fixed triangles, respecting holes.

        Vectorized point-in-triangle tests are done once during model setup.
        This is O(number of points * number of triangles), not a per-step cost.
        Points on an edge are assigned deterministically to its first triangle.
        """
        x = np.asarray(points, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
            raise ValueError("points must be finite with shape (N,2)")
        if not 0 <= tolerance <= 1e-6 or chunk_size < 1:
            raise ValueError("Invalid interpolation tolerance or chunk_size")
        idx, weights = [], []
        for first in range(0, len(x), chunk_size):
            p = x[first:first + chunk_size]
            uv = np.einsum("tij,ntj->nti", self._inverse,
                           p[:, None, :] - self._origin)
            b = np.concatenate((1 - uv.sum(axis=2, keepdims=True), uv), axis=2)
            inside = np.all(b >= -tolerance, axis=2) & np.all(
                b <= 1 + tolerance, axis=2)
            bad = np.flatnonzero(~np.any(inside, axis=1))
            if len(bad):
                row = first + int(bad[0])
                raise ValueError(f"Point {row} at {x[row].tolist()} "
                                 "is outside the mesh or in a hole")
            ti = np.argmax(inside, axis=1)
            w = b[np.arange(len(p)), ti]
            # Only round-off at boundaries is removed; no station is snapped.
            w = np.maximum(w, 0)
            w /= w.sum(axis=1, keepdims=True)
            idx.append(self.triangles[ti])
            weights.append(w)
        ids = np.concatenate(idx) if idx else np.empty((0, 3), dtype=np.int64)
        w = np.concatenate(weights) if weights else np.empty((0, 3))
        return Interpolation(ids, w, self.n_vertices)

    def station_matrix(self, points):
        return self.interpolation(points).matrix()

    def save(self, path):
        np.savez_compressed(path, vertices=self.vertices,
                            triangles=self.triangles)

    @classmethod
    def from_grid(cls, x, y):
        """Split each cell of a fixed Cartesian grid into two triangles.

        Parameters
        ----------
        x, y : (Nx,), (Ny,) np.ndarray
            Finite, strictly increasing axis coordinates, with at least
            two entries per axis. Vertices are stored with x changing fastest.

        Returns
        -------
        mesh : TriMesh
            One fixed rectangular triangulation, without refinement levels.
        """
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        for axis in (x, y):
            if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                    or np.any(np.diff(axis) <= 0)):
                raise ValueError("Grid axes must be finite and increasing")
        X, Y = np.meshgrid(x, y)
        vertices = np.column_stack((X.ravel(), Y.ravel()))
        cells = np.arange(len(x) * len(y)).reshape(len(y), len(x))
        a, b = cells[:-1, :-1].ravel(), cells[:-1, 1:].ravel()
        c, d = cells[1:, :-1].ravel(), cells[1:, 1:].ravel()
        triangles = np.stack((np.column_stack((a, b, d)),
                              np.column_stack((a, d, c))), axis=1)
        return cls(vertices, triangles.reshape(-1, 3))

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            if not {"vertices", "triangles"}.issubset(data.files):
                raise ValueError(
                    "Mesh NPZ must contain vertices and triangles"
                )
            return cls(data["vertices"], data["triangles"])
