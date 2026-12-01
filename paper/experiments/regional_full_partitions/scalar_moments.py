"""Compress positive area moments for scalar spatial GEV return levels."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numba as nb
import numpy as np
from scipy.stats import poisson

HERE = Path(__file__).resolve().parent
REGIONAL = HERE.with_name('regional_area_experiments')
sys.path.insert(0, str(REGIONAL))
from draw_adapter import DrawAdapter

PAIRS = np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int64)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def scan_field_bounds(country):
    """Bound parent log-scale ranges over every existing saved field draw."""
    adapter = DrawAdapter(country)
    adapter.ensure_gaussian_cache(progress=False)
    folder = HERE / 'cache' / country
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'field_bounds.json'
    signature = adapter.source_manifest()['signature']
    if path.exists():
        report = read_json(path)
        if report['adapter_source_signature'] != signature:
            raise ValueError('Saved field bounds have different inputs')
        assert file_hash(path.with_suffix('.npz')) == report['arrays_sha256']
        return report

    triangles = np.asarray(adapter.mesh.triangles)
    largest = np.zeros(len(triangles))
    extrema = [np.inf, -np.inf]
    arrays = [adapter.mesh_eta.reshape(-1, adapter.n_vertices),
              np.load(adapter.cache / 'eta.npy', mmap_mode='r')]
    for method, fields in zip(['MCMC', 'MQ'], arrays):
        maximum = np.zeros(len(triangles))
        for first in range(0, len(fields), 128):
            block = fields[first:first + 128]
            extrema[0] = min(extrema[0], float(block.min()))
            extrema[1] = max(extrema[1], float(block.max()))
            ranges = np.ptp(block[:, triangles], axis=2)
            maximum = np.maximum(maximum, ranges.max(axis=0))
        largest = np.maximum(largest, maximum)
        if method == 'MQ':
            for correction in ['TAYLOR_THIRD', 'VBC']:
                shift = adapter.field_shifts[correction][adapter.n_vertices:]
                bound = maximum + np.ptp(shift[triangles], axis=1)
                largest = np.maximum(largest, bound)
    np.savez(path.with_suffix('.npz'), maximum_parent_eta_range=largest)
    report = dict(prepared_utc=datetime.now(timezone.utc).isoformat(),
        country=country, adapter_source_signature=signature,
        model_fingerprint=adapter.model_fingerprint,
        all_retained_MCMC_draws=adapter.mcmc_draws,
        paired_draws_per_approximation=adapter.approximation_draws,
        eta_extrema_MCMC_MQ=extrema,
        range_bound='Maximum MCMC parent range and MQ maximum range plus '
                    'the TMC/VBC deterministic shift range for that parent.',
        maximum_parent_range=float(largest.max()),
        arrays_sha256=file_hash(path.with_suffix('.npz')),
        canonical_sources_modified=False, additional_sampling=False)
    write_json(path, report)
    return report


def choose_degrees(ranges, relative_tolerance):
    degrees = np.zeros(len(ranges), dtype=np.int64)
    for j, value in enumerate(ranges):
        degree = int(poisson.isf(relative_tolerance, value)) if value else 0
        while poisson.sf(degree, value) > relative_tolerance:
            degree += 1
        degrees[j] = degree
    return degrees


@nb.njit(cache=False)
def fill_coefficients(H, G, C, bary, J, left, right, degree):
    for i in range(degree + 1):
        for j in range(degree - i + 1):
            H[i, j], C[i, j] = 0., 0.
    H[0, 0] = 1.
    for vertex in range(3):
        a, b = bary[vertex, left], bary[vertex, right]
        for i in range(degree + 1):
            for j in range(degree - i + 1):
                value = H[i, j]
                if i:
                    value += a * H[i - 1, j]
                if j:
                    value += b * H[i, j - 1]
                H[i, j] = value
    for vertex in range(3):
        for i in range(degree + 1):
            for j in range(degree - i + 1):
                G[i, j] = H[i, j]
        a, b = bary[vertex, left], bary[vertex, right]
        for i in range(degree + 1):
            for j in range(degree - i + 1):
                value = G[i, j]
                if i:
                    value += a * G[i - 1, j]
                if j:
                    value += b * G[i, j - 1]
                G[i, j] = value
                C[i, j] += J[vertex] * value


@nb.njit(cache=False, parallel=True)
def compress_cells(bary, positive_bary, J, weights, starts, degrees, offsets,
                   factors):
    moments = np.zeros(offsets[-1])
    location = np.zeros((len(degrees), 3))
    for group in nb.prange(len(degrees)):
        degree = degrees[group]
        terms = (degree + 1) * (degree + 2) // 2
        compensation = np.zeros(3 * terms)
        location_compensation = np.zeros(3)
        H = np.empty((degree + 1, degree + 1))
        G, C = np.empty_like(H), np.empty_like(H)
        for cell in range(starts[group], starts[group + 1]):
            total_J = J[cell].sum()
            for vertex in range(3):
                a, b, c = bary[cell, :, vertex]
                amount = weights[cell] * ((a + b + c) * total_J
                    + a * J[cell, 0] + b * J[cell, 1] + c * J[cell, 2]) / 12
                corrected = amount - location_compensation[vertex]
                total = location[group, vertex] + corrected
                location_compensation[vertex] = (
                    total - location[group, vertex] - corrected)
                location[group, vertex] = total
            for anchor in range(3):
                fill_coefficients(H, G, C, positive_bary[cell], J[cell],
                    PAIRS[anchor, 0], PAIRS[anchor, 1], degree)
                position = anchor * terms
                for i in range(degree + 1):
                    for j in range(degree - i + 1):
                        amount = weights[cell] * factors[i + j] * C[i, j]
                        corrected = amount - compensation[position]
                        index = offsets[group] + position
                        total = moments[index] + corrected
                        compensation[position] = (
                            total - moments[index] - corrected)
                        moments[index] = total
                        position += 1
    return moments, location


def prepare_cache(country, geometry_path, output, relative_tolerance=1e-13):
    """Prepare positive moments without modifying the supplied geometry."""
    bounds = scan_field_bounds(country)
    adapter = DrawAdapter(country)
    arrays = np.load(HERE / 'cache' / country / 'field_bounds.npz')
    maximum_ranges = arrays['maximum_parent_eta_range']
    with np.load(geometry_path) as saved:
        geometry = {name: saved[name].copy() for name in saved.files}
    region = geometry['region_index']
    parent = geometry['parent_triangle_index']
    keys = region * len(maximum_ranges) + parent
    if np.any(np.diff(keys) < 0):
        raise ValueError('Geometry must be ordered by region and parent')
    starts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1, len(keys)]
    groups = starts[:-1]
    group_region, group_parent = region[groups], parent[groups]
    ids = geometry['vertex_ids'][groups]
    np.testing.assert_array_equal(ids, adapter.mesh.triangles[group_parent])
    degrees = choose_degrees(maximum_ranges[group_parent], relative_tolerance)
    terms = (degrees + 1) * (degrees + 2) // 2
    offsets = np.r_[0, np.cumsum(3 * terms)]

    bary = geometry['barycentric']
    positive = np.maximum(bary, 0.)
    positive /= positive.sum(axis=2, keepdims=True)
    changes = np.abs(positive - bary).sum(axis=2).max(axis=1)
    if changes.max() > 1e-10:
        raise ValueError('Scale basis needs more than a round-off repair')
    deltas = np.zeros(int(region.max()) + 1)
    np.maximum.at(deltas, region, changes)
    J, weights = geometry['jacobian'], geometry['native_weight']
    assert J.min() > 0 and weights.min() > 0
    factors = np.empty(int(degrees.max()) + 1)
    factors[0] = 1 / 3
    for k in range(1, len(factors)):
        factors[k] = factors[k - 1] / (k + 3)
    moments, location = compress_cells(bary, positive, J, weights, starts,
                                       degrees, offsets, factors)
    mass = np.bincount(group_region, weights=moments[offsets[:-1]])
    np.testing.assert_allclose(mass, 1, atol=1e-10, rtol=0)
    assert moments.min() >= 0
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, moments=moments, location=location, vertex_ids=ids,
        region_index=group_region, degrees=degrees, offsets=offsets,
        maximum_parent_eta_range=maximum_ranges[group_parent],
        maximum_basis_L1_change=deltas)
    report = dict(prepared_utc=datetime.now(timezone.utc).isoformat(),
        country=country, geometry_sha256=file_hash(geometry_path),
        arrays_sha256=file_hash(output),
        adapter_source_signature=bounds['adapter_source_signature'],
        model_fingerprint=bounds['model_fingerprint'],
        relative_Taylor_tail_tolerance=relative_tolerance,
        maximum_actual_Poisson_tail=float(poisson.sf(
            degrees, maximum_ranges[group_parent]).max()),
        clipped_cells=len(keys), parent_region_groups=len(groups),
        moment_coefficients=len(moments), cache_bytes=output.stat().st_size,
        degree_range=[int(degrees.min()), int(degrees.max())],
        region_area_masses=mass.tolist(),
        scale_basis_roundoff_projection=dict(
            maximum_vertex_L1_change=float(changes.max()),
            per_region_maximum_L1_change=deltas.tolist(),
            affected_cell_count=int(np.count_nonzero(changes)),
            location_uses_original_basis=True,
            native_J_and_physical_weights_unchanged=True),
        canonical_geometry_modified=False, additional_sampling=False,
        source_sha256=file_hash(Path(__file__)))
    write_json(output.with_suffix('.json'), report)
    return report


@nb.njit(cache=False, parallel=True)
def evaluate_scalar(mu, eta, coefficients, ids, regions, degrees, offsets,
                    moments, location, deltas, relative_tolerance):
    region_count = len(deltas)
    values = np.zeros((len(mu), region_count))
    errors = np.zeros_like(values)
    for draw in nb.prange(len(mu)):
        scale = np.zeros(region_count)
        largest_eta = np.max(np.abs(eta[draw]))
        for group in range(len(ids)):
            nodes, degree = ids[group], degrees[group]
            anchor = 0
            if eta[draw, nodes[1]] < eta[draw, nodes[anchor]]:
                anchor = 1
            if eta[draw, nodes[2]] < eta[draw, nodes[anchor]]:
                anchor = 2
            center = eta[draw, nodes[anchor]]
            a = eta[draw, nodes[PAIRS[anchor, 0]]] - center
            b = eta[draw, nodes[PAIRS[anchor, 1]]] - center
            terms = (degree + 1) * (degree + 2) // 2
            position = offsets[group] + anchor * terms
            integral, power_a = 0., 1.
            for i in range(degree + 1):
                power_b = 1.
                for j in range(degree - i + 1):
                    integral += moments[position] * power_a * power_b
                    position += 1
                    power_b *= b
                power_a *= a
            region = regions[group]
            scale[region] += math.exp(center) * integral
            values[draw, region] += (location[group, 0] * mu[draw, nodes[0]]
                + location[group, 1] * mu[draw, nodes[1]]
                + location[group, 2] * mu[draw, nodes[2]])
        for region in range(region_count):
            component = coefficients[draw] * scale[region]
            values[draw, region] += component
            epsilon = deltas[region] * largest_eta
            errors[draw, region] = component * (math.expm1(epsilon)
                + relative_tolerance) / (1 - relative_tolerance)
    return values, errors


def integrate_saved(mu, eta, coefficients, cache, relative_tolerance=1e-13):
    return evaluate_scalar(mu, eta, coefficients, cache['vertex_ids'],
        cache['region_index'], cache['degrees'], cache['offsets'],
        cache['moments'], cache['location'], cache['maximum_basis_L1_change'],
        relative_tolerance)
