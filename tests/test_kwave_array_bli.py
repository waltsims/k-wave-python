"""Old-vs-new checks for vectorized kWaveArray BLI weights."""

import numpy as np
import pytest

from kwave.kgrid import kWaveGrid
from kwave.utils.conversion import tol_star
from kwave.utils.interp import get_delta_bli
from kwave.utils.kwave_array import kWaveArray, off_grid_points
from kwave.utils.math import sinc
from kwave.utils.matlab import matlab_assign, matlab_mask


def _reference_star_bli(kgrid, points, scale, bli_tolerance, mask_only=False, single_precision=False):
    """Per-point truncated-sinc BLI used before vectorization."""
    if np.isscalar(scale):
        scale = scale * np.ones(points.shape[1])
    dtype = bool if mask_only else (np.float32 if single_precision else np.float64)
    if kgrid.dim == 1:
        field = np.zeros((kgrid.Nx, 1), dtype=dtype)
    elif kgrid.dim == 2:
        field = np.zeros((kgrid.Nx, kgrid.Ny), dtype=dtype)
    else:
        field = np.zeros((kgrid.Nx, kgrid.Ny, kgrid.Nz), dtype=dtype)

    dxs = [kgrid.dx, kgrid.dy, kgrid.dz][: kgrid.dim]
    grid_vecs = [kgrid.x_vec, kgrid.y_vec, kgrid.z_vec][: kgrid.dim]
    for point_ind in range(points.shape[1]):
        point = np.asarray(points[:, point_ind], dtype=float).reshape(-1)
        _, *ijk = tol_star(bli_tolerance, kgrid, point, False)
        ijk = [np.asarray(ix).astype(int).ravel() for ix in ijk[: kgrid.dim]]
        xyz = np.column_stack([np.asarray(grid_vecs[d]).ravel()[ijk[d]] for d in range(kgrid.dim)])
        flat = ijk[0].copy()
        stride = kgrid.Nx
        for d in range(1, kgrid.dim):
            flat = flat + stride * ijk[d]
            stride *= [kgrid.Nx, kgrid.Ny, kgrid.Nz][d - 1]
        if mask_only:
            field = matlab_assign(field, flat, True)
            continue
        bli = np.prod(sinc(np.pi / np.array(dxs) * (xyz - point)), axis=1)
        updated = matlab_mask(field, flat).squeeze(axis=-1) + scale[point_ind] * bli
        field = matlab_assign(field, flat, updated)
    return field


def _array_2d():
    dx = 0.2e-3
    kgrid = kWaveGrid([64, 64], [dx, dx])
    karray = kWaveArray()
    for i in range(4):
        y = (1.75 * (i - 1.5) + 0.3) * dx
        karray.add_rect_element([-8.3 * dx, y], 3 * dx, 3 * dx, 15.0)
    karray.add_disc_element([2.1 * dx, -3.4 * dx], 6 * dx)
    karray.add_arc_element([0.2 * dx, 4.3 * dx], 8 * dx, 5 * dx, [0.2 * dx, -2.0 * dx])
    return kgrid, karray


def _array_3d():
    dx = 0.2e-3
    kgrid = kWaveGrid([32, 32, 32], [dx, dx, dx])
    karray = kWaveArray()
    karray.add_rect_element([0.3 * dx, 0.2 * dx, -6.3 * dx], 3 * dx, 3 * dx, [0, 0, 15])
    karray.add_disc_element([0.1 * dx, 0.4 * dx, -5.2 * dx], 5 * dx, [0.1 * dx, 0.4 * dx, 4 * dx])
    karray.add_bowl_element([0.0, 0.0, -4.5 * dx], 10 * dx, 6 * dx, [0.0, 0.0, 5 * dx])
    return kgrid, karray


def _assert_array_matches_reference(kgrid, karray, order="C"):
    rng = np.random.default_rng(0)
    source = rng.standard_normal((karray.number_elements, 6))
    mask = np.zeros_like(karray.get_array_binary_mask(kgrid))
    weights = np.zeros_like(karray.get_array_grid_weights(kgrid), dtype=float)
    ref_weights = []
    for element_num in range(karray.number_elements):
        points, scale = _element_points(karray, kgrid, element_num)
        ref_w = _reference_star_bli(kgrid, points, scale, karray.bli_tolerance, single_precision=karray.single_precision)
        ref_m = _reference_star_bli(kgrid, points, scale, karray.bli_tolerance, mask_only=True)
        new_w = karray.get_element_grid_weights(kgrid, element_num)
        new_m = karray.get_element_binary_mask(kgrid, element_num)
        rtol, atol = (1e-5, 1e-6) if karray.single_precision else (1e-12, 1e-12)
        assert np.array_equal(new_m, ref_m)
        assert np.allclose(new_w, ref_w, rtol=rtol, atol=atol)
        mask |= ref_m
        weights += ref_w
        ref_weights.append(ref_w)

    rtol, atol = (1e-5, 1e-6) if karray.single_precision else (1e-12, 1e-12)
    assert np.array_equal(karray.get_array_binary_mask(kgrid), mask)
    assert np.allclose(karray.get_array_grid_weights(kgrid), weights, rtol=rtol, atol=atol)

    mask_ind = np.where(mask.ravel(order=order) != 0)[0]
    distributed = np.zeros((len(mask_ind), source.shape[1]))
    combined = np.zeros((karray.number_elements, source.shape[1]))
    sensor = rng.standard_normal((len(mask_ind), source.shape[1]))
    for element_num, ref_w in enumerate(ref_weights):
        w_flat = np.asarray(ref_w).ravel(order=order)
        nz = np.where(w_flat != 0)[0]
        local = np.isin(mask_ind, nz)
        distributed[local] += w_flat[nz, None] * source[element_num]
        combined[element_num] = np.sum(sensor[local] * w_flat[nz, None], axis=0)
        combined[element_num] /= karray.elements[element_num].measure / kgrid.dx ** karray.elements[element_num].dim

    assert np.allclose(karray.get_distributed_source_signal(kgrid, source, order=order), distributed, rtol=rtol, atol=atol)
    assert np.allclose(karray.combine_sensor_data(kgrid, sensor, order=order), combined, rtol=rtol, atol=atol)


def _element_points(karray, kgrid, element_num):
    """Rebuild the trimmed integration points used by get_off_grid_points."""
    from math import ceil

    from kwave.utils.mapgen import make_cart_arc, make_cart_bowl, make_cart_disc, make_cart_rect, trim_cart_points

    element = karray.elements[element_num]
    m_grid = element.measure / kgrid.dx**element.dim
    m_integration = ceil(m_grid * karray.upsampling_rate)
    if element.type == "rect":
        points = make_cart_rect(karray.affine(element.position), element.length, element.width, element.orientation, m_integration)
    elif element.type == "disc":
        points = make_cart_disc(
            karray.affine(element.position), element.diameter / 2, karray.affine(element.focus_position), m_integration, False, 0
        )
    elif element.type == "arc":
        points = make_cart_arc(
            karray.affine(element.position),
            element.radius_of_curvature,
            element.diameter,
            karray.affine(element.focus_position),
            m_integration,
        )
    elif element.type == "bowl":
        points = make_cart_bowl(
            karray.affine(element.position),
            element.radius_of_curvature,
            element.diameter,
            karray.affine(element.focus_position),
            m_integration,
        )
    else:
        raise AssertionError(element.type)
    n_generated = points.shape[1]
    points = trim_cart_points(kgrid, points)
    return points, m_grid / n_generated


@pytest.mark.parametrize("order", ["C", "F"])
def test_2d_rect_disc_arc_match_reference(order):
    _assert_array_matches_reference(*_array_2d(), order=order)


@pytest.mark.parametrize("order", ["C", "F"])
def test_3d_rect_disc_bowl_match_reference(order):
    _assert_array_matches_reference(*_array_3d(), order=order)


def test_single_precision_matches_reference():
    kgrid, _ = _array_2d()
    karray = kWaveArray(single_precision=True)
    karray.add_rect_element([0.3e-3, 0.2e-3], 0.6e-3, 0.6e-3, 15.0)
    karray.add_disc_element([-0.24e-3, 0.14e-3], 0.8e-3)
    _assert_array_matches_reference(kgrid, karray, order="C")


def test_anisotropic_and_ongrid_points_match_reference():
    kgrid = kWaveGrid([40, 50], [0.1e-3, 0.3e-3])
    karray = kWaveArray(bli_tolerance=0.1, upsampling_rate=6)
    karray.add_rect_element([0.0, 0.0], 0.8e-3, 0.6e-3, 0.0)
    karray.add_rect_element([0.05e-3, -0.12e-3], 0.8e-3, 0.6e-3, 25.0)
    _assert_array_matches_reference(kgrid, karray, order="F")


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_off_grid_points_match_reference(dim):
    spacing = [0.1e-3] * dim
    kgrid = kWaveGrid([24] * dim, spacing)
    coords = [np.asarray(v).ravel() for v in (kgrid.x_vec, kgrid.y_vec, kgrid.z_vec)[:dim]]
    off_grid = np.array([c[8] + 0.3 * spacing[d] for d, c in enumerate(coords)])
    on_grid = np.array([c[12] for c in coords])
    points = np.column_stack([off_grid, on_grid])
    scale = np.array([0.7, 1.1])
    ref_w = _reference_star_bli(kgrid, points, scale, 0.05)
    ref_m = _reference_star_bli(kgrid, points, scale, 0.05, mask_only=True)
    assert np.allclose(off_grid_points(kgrid, points, scale, 0.05), ref_w, rtol=1e-12, atol=1e-12)
    assert np.array_equal(off_grid_points(kgrid, points, scale, 0.05, mask_only=True), ref_m)
    assert np.allclose(off_grid_points(kgrid, points, scale.tolist(), 0.05), ref_w, rtol=1e-12, atol=1e-12)
    assert np.allclose(off_grid_points(kgrid, points, scale[:, None], 0.05), ref_w, rtol=1e-12, atol=1e-12)


def test_empty_and_far_points_match_reference():
    kgrid = kWaveGrid([16, 16], [0.1e-3, 0.1e-3])
    empty = np.zeros((2, 0))
    assert np.array_equal(off_grid_points(kgrid, empty, 1.0, 0.05, mask_only=True), np.zeros((16, 16), dtype=bool))
    assert np.allclose(off_grid_points(kgrid, empty, 1.0, 0.05), 0.0)
    far = np.array([[1.0], [1.0]])
    assert np.allclose(off_grid_points(kgrid, far, 1.0, 0.05), _reference_star_bli(kgrid, far, 1.0, 0.05), rtol=1e-12, atol=1e-12)
    assert np.array_equal(
        off_grid_points(kgrid, far, 1.0, 0.05, mask_only=True), _reference_star_bli(kgrid, far, 1.0, 0.05, mask_only=True)
    )


def test_boundary_element_matches_reference():
    dx = 0.2e-3
    kgrid = kWaveGrid([32, 32], [dx, dx])
    karray = kWaveArray()
    karray.add_rect_element([float(np.asarray(kgrid.x_vec).ravel()[-1]), 0.0], 4 * dx, 3 * dx, 0.0)
    _assert_array_matches_reference(kgrid, karray, order="C")


def _reference_exact_bli(kgrid, points, scale):
    """Full-grid exact BLI: product of 1D periodic delta kernels."""
    if np.isscalar(scale):
        scale = scale * np.ones(points.shape[1])
    weights = np.zeros(_grid_shape_for_test(kgrid), dtype=float)
    for point_ind in range(points.shape[1]):
        point = points[:, point_ind]
        if kgrid.dim == 1:
            bli = get_delta_bli(int(kgrid.Nx), kgrid.dx, kgrid.x_vec, point[0])
        elif kgrid.dim == 2:
            bli_x = get_delta_bli(int(kgrid.Nx), kgrid.dx, kgrid.x_vec, point[0])
            bli_y = get_delta_bli(int(kgrid.Ny), kgrid.dy, kgrid.y_vec, point[1])
            bli = bli_x @ bli_y.T
        else:
            bli_x = get_delta_bli(int(kgrid.Nx), kgrid.dx, kgrid.x_vec, point[0])
            bli_y = get_delta_bli(int(kgrid.Ny), kgrid.dy, kgrid.y_vec, point[1])
            bli_z = get_delta_bli(int(kgrid.Nz), kgrid.dz, kgrid.z_vec, point[2])
            bli = np.reshape(np.kron(bli_y @ bli_z.T, bli_x), (kgrid.Nx, kgrid.Ny, kgrid.Nz))
        weights = weights + scale[point_ind] * bli
    return weights


def _grid_shape_for_test(kgrid):
    if kgrid.dim == 1:
        return (kgrid.Nx, 1)
    if kgrid.dim == 2:
        return (kgrid.Nx, kgrid.Ny)
    return (kgrid.Nx, kgrid.Ny, kgrid.Nz)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_exact_bli_matches_reference(dim):
    kgrid = kWaveGrid([16] * dim, [0.1e-3] * dim)
    coords = [np.asarray(v).ravel() for v in (kgrid.x_vec, kgrid.y_vec, kgrid.z_vec)[:dim]]
    points = np.array([[c[6] + 0.25 * 0.1e-3] for c in coords])
    ref = _reference_exact_bli(kgrid, points, 0.8)
    got = off_grid_points(kgrid, points, 0.8, 0.05, bli_type="exact")
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-12)
    assert np.array_equal(off_grid_points(kgrid, points, 0.8, 0.05, bli_type="exact", mask_only=True), np.ones_like(got, dtype=bool))


def test_exact_array_distribute_and_combine_match_reference():
    dx = 0.2e-3
    kgrid = kWaveGrid([16, 16, 16], [dx, dx, dx])
    karray = kWaveArray(bli_type="exact", upsampling_rate=2)
    karray.add_disc_element([0.0, 0.0, -4 * dx], 4 * dx, [0.0, 0.0, 4 * dx])
    points, scale = _element_points(karray, kgrid, 0)
    ref_w = _reference_exact_bli(kgrid, points, scale)
    assert np.allclose(karray.get_element_grid_weights(kgrid, 0), ref_w, rtol=1e-12, atol=1e-12)
    source = np.array([[1.0, -0.5, 0.25]])
    mask = np.ones(ref_w.shape, dtype=bool)
    distributed = ref_w.ravel(order="C")[:, None] * source
    sensor = np.arange(distributed.size, dtype=float).reshape(distributed.shape)
    combined = np.sum(sensor * ref_w.ravel(order="C")[:, None], axis=0) / (karray.elements[0].measure / dx**2)
    assert np.array_equal(karray.get_array_binary_mask(kgrid), mask)
    assert np.allclose(karray.get_distributed_source_signal(kgrid, source, order="C"), distributed, rtol=1e-12, atol=1e-12)
    assert np.allclose(karray.combine_sensor_data(kgrid, sensor, order="C"), combined[None, :], rtol=1e-12, atol=1e-12)


def test_zero_scale_distribute_is_zero():
    kgrid, karray = _array_2d()
    source = np.zeros((karray.number_elements, 3))
    distributed = karray.get_distributed_source_signal(kgrid, source, order="C")
    assert np.allclose(distributed, 0.0)


def test_off_grid_points_rejects_bad_scale_and_mask_flag():
    kgrid = kWaveGrid([8, 8], [0.1e-3, 0.1e-3])
    points = np.zeros((2, 2))
    with pytest.raises(ValueError, match="scale"):
        off_grid_points(kgrid, points, [1.0], 0.05)
    with pytest.raises(ValueError, match="mask_only"):
        off_grid_points(kgrid, points, 1.0, 0.05, mask_only=1)
