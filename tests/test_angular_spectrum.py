import numpy as np
import pytest

from kwave.utils.angular_spectrum import angular_spectrum
from kwave.utils.angular_spectrum_cw import angular_spectrum_cw


@pytest.mark.parametrize("nt", [23, 24])
@pytest.mark.parametrize("z_pos, scale", [(0.0, 1.0), (1e-3, 0.25)])
def test_angular_spectrum_records_time_series(nt, z_pos, scale):
    # Include energy at the highest non-Nyquist bin, whose conjugate must be restored.
    frequency_bin = (nt - 1) // 2
    signal = 1 + np.sin(2 * np.pi * frequency_bin * np.arange(nt) / nt)
    input_plane = signal.reshape(1, 1, nt)
    dx, sound_speed = 1e-3, 1500
    dt = 0.99 * dx / sound_speed

    pressure_max, pressure_time = angular_spectrum(input_plane, dx, dt, z_pos, sound_speed, record_time_series=True)

    # At nonzero z, angular restriction keeps only spatial DC on the 2x2
    # padded grid. Retarded time cancels its propagation phase.
    expected_time = input_plane * scale
    assert pressure_time.shape == (1, 1, nt, 1)
    np.testing.assert_allclose(pressure_time[..., 0], expected_time, atol=1e-12)
    np.testing.assert_allclose(pressure_max[..., 0], expected_time.max(axis=2), atol=1e-12)


def test_angular_spectrum_data_cast_single():
    rng = np.random.default_rng(42)
    nx, ny, nt = 6, 6, 16
    dx, sound_speed = 1e-3, 1500
    dt = 0.5 * dx / sound_speed
    t = np.arange(nt) * dt
    envelope = np.sin(2 * np.pi * 400_000 * t)
    spatial = rng.uniform(0.5, 1.5, size=(nx, ny, 1))
    input_plane = spatial * envelope.reshape(1, 1, nt)
    z_pos = 2e-3

    p_max_double, p_time_double = angular_spectrum(input_plane, dx, dt, z_pos, sound_speed, data_cast="double", record_time_series=True)
    p_max_single, p_time_single = angular_spectrum(input_plane, dx, dt, z_pos, sound_speed, data_cast="single", record_time_series=True)

    assert p_max_single.dtype == np.float32
    assert p_time_single.dtype == np.float32
    np.testing.assert_allclose(p_max_single, p_max_double, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(p_time_single, p_time_double, rtol=1e-5, atol=1e-5)

    p_max_recast = angular_spectrum(input_plane, dx, dt, z_pos, sound_speed, data_cast="single", data_recast=True)
    assert p_max_recast.dtype == np.float64
    np.testing.assert_allclose(p_max_recast, p_max_double, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("medium", [1500, {"sound_speed": 1500, "alpha_coeff": 0.5, "alpha_power": 1.5}])
def test_angular_spectrum_cw_data_cast_single(medium):
    rng = np.random.default_rng(7)
    input_plane = rng.uniform(0.2, 1.0, size=(8, 8))
    dx = 1e-3
    z_pos = 2e-3
    f0 = 500_000

    p_double = angular_spectrum_cw(input_plane, dx, z_pos, f0, medium, data_cast="double")
    p_single = angular_spectrum_cw(input_plane, dx, z_pos, f0, medium, data_cast="single")

    assert p_single.dtype == np.complex64
    np.testing.assert_allclose(p_single, p_double, rtol=1e-5, atol=1e-5)

    p_recast = angular_spectrum_cw(input_plane, dx, z_pos, f0, medium, data_cast="single", data_recast=True)
    assert p_recast.dtype == np.complex128
    np.testing.assert_allclose(p_recast, p_double, rtol=1e-5, atol=1e-5)
