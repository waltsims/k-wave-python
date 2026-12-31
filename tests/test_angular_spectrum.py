import numpy as np
import pytest

from kwave.utils.angular_spectrum import angular_spectrum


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
