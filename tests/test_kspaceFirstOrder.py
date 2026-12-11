"""Tests for the unified kspaceFirstOrder entry point — error handling and dispatch."""
import os
import tempfile

import numpy as np
import pytest

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import _normalize_pml, _strip_pml, kspaceFirstOrder


@pytest.fixture
def sim_2d():
    kgrid = kWaveGrid(Vector([64, 64]), Vector([0.1e-3, 0.1e-3]))
    kgrid.setTime(50, 1e-8)
    source = kSource()
    source.p0 = np.zeros((64, 64))
    source.p0[32, 32] = 1.0
    return kgrid, kWaveMedium(sound_speed=1500), source, kSensor(mask=np.ones((64, 64), dtype=bool))


class TestNormalizePml:
    def test_scalar(self):
        assert _normalize_pml(10, 2) == (10, 10)
        assert _normalize_pml(10, 3) == (10, 10, 10)

    def test_tuple(self):
        assert _normalize_pml((10, 20), 2) == (10, 20)
        assert _normalize_pml((15,), 3) == (15, 15, 15)

    def test_short_tuple_padded(self):
        # 2-element tuple in 3-D pads z with last value
        assert _normalize_pml((20, 15), 3) == (20, 15, 15)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="got 0 elements"):
            _normalize_pml((), 3)

    def test_wrong_length(self):
        with pytest.raises(ValueError, match="got 3 elements"):
            _normalize_pml((10, 20, 30), 2)


class TestErrors:
    def test_time_not_set(self):
        kgrid = kWaveGrid(Vector([64, 64]), Vector([0.1e-3, 0.1e-3]))
        source = kSource()
        with pytest.raises(ValueError, match="kgrid.Nt and kgrid.dt must be set"):
            kspaceFirstOrder(kgrid, kWaveMedium(sound_speed=1500), source, kSensor(mask=np.ones((64, 64), dtype=bool)))

    def test_unknown_backend(self, sim_2d):
        kgrid, medium, source, sensor = sim_2d
        with pytest.raises(ValueError, match="Unknown backend"):
            kspaceFirstOrder(kgrid, medium, source, sensor, backend="unknown")

    def test_python_backend_runs(self, sim_2d):
        kgrid, medium, source, sensor = sim_2d
        result = kspaceFirstOrder(kgrid, medium, source, sensor, backend="python")
        assert "p" in result
        assert result["p"].shape == (int(sensor.mask.sum()), int(kgrid.Nt))

    def test_cpp_save_only(self, sim_2d):
        kgrid, medium, source, sensor = sim_2d
        result = kspaceFirstOrder(kgrid, medium, source, sensor, backend="cpp", save_only=True, data_path=tempfile.mkdtemp())
        assert "input_file" in result and "output_file" in result
        assert os.path.exists(result["input_file"])


def _run_small(shape, record, *, sensor_mask=None, **options):
    grid = kWaveGrid(list(shape), [1e-4] * len(shape))
    grid.setTime(6, 1e-8)
    medium = kWaveMedium(sound_speed=1500, density=1000)
    source = kSource()
    source.p0 = np.zeros(shape)
    source.p0[tuple(n // 2 for n in shape)] = 1.0
    mask = np.ones(shape, dtype=bool) if sensor_mask is None else sensor_mask
    sensor = kSensor(mask=mask, record=record)
    return kspaceFirstOrder(
        grid,
        medium,
        source,
        sensor,
        smooth_p0=False,
        quiet=True,
        backend="python",
        **options,
    )


class TestPmlOutputCropping:
    """Regression tests for issue #826: user-grid contract for final snapshots and sensor aggregates."""

    @pytest.mark.parametrize(
        "shape,vel_keys",
        [
            ((16,), ("ux_final",)),
            ((16, 16), ("ux_final", "uy_final")),
            ((10, 12, 14), ("ux_final", "uy_final", "uz_final")),
        ],
    )
    @pytest.mark.parametrize("pml_inside", [True, False])
    @pytest.mark.parametrize("pml_alpha", [2.0, 0.0])
    def test_final_snapshots_match_user_grid(self, shape, vel_keys, pml_inside, pml_alpha):
        record = ["p", "p_final", *vel_keys]
        result = _run_small(shape, record, pml_size=2, pml_inside=pml_inside, pml_alpha=pml_alpha)
        assert result["p_final"].shape == shape
        for key in vel_keys:
            assert result[key].shape == shape
        np.testing.assert_allclose(result["p_final"], result["p"][:, -1].reshape(shape))

    def test_final_snapshots_anisotropic_pml_and_zero_size(self):
        res_aniso = _run_small(
            (16, 18),
            ["p", "p_final", "ux_final", "uy_final"],
            pml_size=(2, 3),
            pml_alpha=(2.0, 0.0),
            pml_inside=False,
        )
        assert res_aniso["p_final"].shape == (16, 18)
        assert res_aniso["ux_final"].shape == (16, 18)
        assert res_aniso["uy_final"].shape == (16, 18)
        np.testing.assert_allclose(res_aniso["p_final"], res_aniso["p"][:, -1].reshape(16, 18))

        res_zero = _run_small((16, 16), ["p", "p_final"], pml_size=0, pml_inside=False)
        assert res_zero["p_final"].shape == (16, 16)
        np.testing.assert_allclose(res_zero["p_final"], res_zero["p"][:, -1].reshape(16, 16))

    def test_1d_outside_pml_full_grid_sensor_aggregates_not_cropped(self):
        record = ["p", "p_max", "p_min", "p_rms", "p_final", "ux", "ux_max", "ux_min", "ux_rms", "ux_final"]
        result = _run_small((16,), record, pml_size=2, pml_inside=False)
        for key in ("p_max", "p_min", "p_rms", "ux_max", "ux_min", "ux_rms", "p_final", "ux_final"):
            assert result[key].shape == (16,)
        np.testing.assert_allclose(result["p_max"], np.max(result["p"], axis=-1))
        np.testing.assert_allclose(result["p_min"], np.min(result["p"], axis=-1))
        np.testing.assert_allclose(result["p_rms"], np.sqrt(np.mean(result["p"] ** 2, axis=-1)))
        np.testing.assert_allclose(result["ux_max"], np.max(result["ux"], axis=-1))
        np.testing.assert_allclose(result["ux_min"], np.min(result["ux"], axis=-1))
        np.testing.assert_allclose(result["ux_rms"], np.sqrt(np.mean(result["ux"] ** 2, axis=-1)))
        np.testing.assert_allclose(result["p_final"], result["p"][:, -1])

    def test_1d_outside_pml_sparse_and_cartesian_sensor_aggregates(self):
        sparse_mask = np.zeros(16, dtype=bool)
        sparse_mask[[4, 11]] = True
        res_sparse = _run_small((16,), ["p", "p_max", "p_min", "p_rms", "p_final"], sensor_mask=sparse_mask, pml_size=4, pml_inside=False)
        assert res_sparse["p_max"].shape == (2,)
        assert res_sparse["p_min"].shape == (2,)
        assert res_sparse["p_rms"].shape == (2,)
        assert res_sparse["p_final"].shape == (16,)
        np.testing.assert_allclose(res_sparse["p_max"], np.max(res_sparse["p"], axis=-1))

        cart_mask = np.array([[-2e-4, 0.0, 2e-4]])  # (1, 3)
        res_cart = _run_small((16,), ["p", "p_max", "p_final"], sensor_mask=cart_mask, pml_size=4, pml_inside=False)
        assert res_cart["p_max"].shape == (3,)
        assert res_cart["p_final"].shape == (16,)
        np.testing.assert_allclose(res_cart["p_max"], np.max(res_cart["p"], axis=-1))

    def test_strip_pml_only_crops_full_grid_fields(self):
        raw = {
            "p_final": np.arange(20),
            "p_max_all": np.arange(20),
            "p_min_all": np.arange(20),
            "p_rms_all": np.arange(20),
            "p_max": np.arange(16),
            "p_min": np.arange(16),
            "p_rms": np.arange(16),
            "ux_max": np.arange(16),
        }
        stripped = _strip_pml(raw, (2,), ndim=1)
        for full_key in ("p_final", "p_max_all", "p_min_all", "p_rms_all"):
            assert stripped[full_key].shape == (16,)
            np.testing.assert_array_equal(stripped[full_key], np.arange(2, 18))
        for agg_key in ("p_max", "p_min", "p_rms", "ux_max"):
            assert stripped[agg_key].shape == (16,)
            np.testing.assert_array_equal(stripped[agg_key], np.arange(16))

    @pytest.mark.parametrize("shape", [(16,), (16, 16)])
    def test_outside_pml_missing_sensor_mask_excludes_pml(self, shape):
        grid = kWaveGrid(list(shape), [1e-4] * len(shape))
        grid.setTime(6, 1e-8)
        medium = kWaveMedium(sound_speed=1500, density=1000)
        source = kSource()
        source.p0 = np.zeros(shape)
        source.p0[tuple(n // 2 for n in shape)] = 1.0
        n_user = int(np.prod(shape))

        # kSensor(mask=None) with aggregates + final snapshot
        sensor = kSensor(mask=None, record=["p", "p_max", "p_min", "p_rms", "p_final"])
        res_mask_none = kspaceFirstOrder(
            grid, medium, source, sensor, pml_size=2, pml_inside=False, smooth_p0=False, quiet=True, backend="python"
        )
        assert res_mask_none["p"].shape == (n_user, 6)
        assert res_mask_none["p_max"].shape == (n_user,)
        assert res_mask_none["p_min"].shape == (n_user,)
        assert res_mask_none["p_rms"].shape == (n_user,)
        assert res_mask_none["p_final"].shape == shape
        np.testing.assert_allclose(res_mask_none["p_final"], res_mask_none["p"][:, -1].reshape(shape))
        np.testing.assert_allclose(res_mask_none["p_max"], np.max(res_mask_none["p"], axis=-1))

        # sensor=None (records entire user grid by default)
        res_sensor_none = kspaceFirstOrder(
            grid, medium, source, None, pml_size=2, pml_inside=False, smooth_p0=False, quiet=True, backend="python"
        )
        assert res_sensor_none["p"].shape == (n_user, 6)
        assert res_sensor_none["p_final"].shape == shape
        np.testing.assert_allclose(res_sensor_none["p_final"], res_sensor_none["p"][:, -1].reshape(shape))
