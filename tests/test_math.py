"""Tests for math utility functions."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kwave import __version__
from kwave.utils.math import (
    Rx,
    Ry,
    Rz,
    _compute_direction,
    compute_linear_transform,
    fourier_shift,
    get_affine_matrix,
    make_affine,
    phase_shift_interpolate,
)


def test_make_affine_2d():
    """Test 2D affine transformation."""
    translation = [1, 2]
    rotation = 45
    matrix = make_affine(translation, rotation)

    # Check matrix shape
    assert matrix.shape == (3, 3)

    # Check translation part
    assert np.allclose(matrix[:2, 2], translation)

    # Check rotation part (45 degrees)
    cos45 = np.cos(np.pi / 4)
    sin45 = np.sin(np.pi / 4)
    expected_rotation = np.array([[cos45, -sin45], [sin45, cos45]])
    assert np.allclose(matrix[:2, :2], expected_rotation)


def test_make_affine_3d():
    """Test 3D affine transformation."""
    translation = [1, 2, 3]
    rotation = [30, 45, 60]
    matrix = make_affine(translation, rotation)

    # Check matrix shape
    assert matrix.shape == (4, 4)

    # Check translation part
    assert np.allclose(matrix[:3, 3], translation)

    # Check that it's a valid rotation matrix
    rotation_part = matrix[:3, :3]
    assert np.allclose(np.dot(rotation_part, rotation_part.T), np.eye(3))
    assert np.allclose(np.linalg.det(rotation_part), 1.0)


class TestMath:
    """Test class for math utility functions."""

    def test_rotation_functions_equivalent(self):
        """Test that Rx, Ry, Rz are equivalent to scipy.spatial.transform.Rotation."""
        angle = 45

        # Test Rx
        with pytest.warns(DeprecationWarning, match="Call to deprecated function.*Rx") as warns:
            assert np.allclose(Rx(angle), Rotation.from_euler("x", angle, degrees=True).as_matrix())
        assert len(warns) == 1
        assert "Deprecated since version 0.4.1" in str(warns[0].message)

        # Test Ry
        with pytest.warns(DeprecationWarning, match="Call to deprecated function.*Ry") as warns:
            assert np.allclose(Ry(angle), Rotation.from_euler("y", angle, degrees=True).as_matrix())
        assert len(warns) == 1
        assert "Deprecated since version 0.4.1" in str(warns[0].message)

        # Test Rz
        with pytest.warns(DeprecationWarning, match="Call to deprecated function.*Rz") as warns:
            assert np.allclose(Rz(angle), Rotation.from_euler("z", angle, degrees=True).as_matrix())
        assert len(warns) == 1
        assert "Deprecated since version 0.4.1" in str(warns[0].message)

    def test_affine_functions_equivalent(self):
        """Test that get_affine_matrix and make_affine are equivalent and properly deprecated."""
        translation = [1, 2, 3]
        rotation = [30, 45, 60]

        # Test deprecation warning
        with pytest.warns(DeprecationWarning, match="Call to deprecated function.*get_affine_matrix") as warns:
            old_result = get_affine_matrix(translation, rotation)

        # Verify warning details
        assert len(warns) == 1
        assert "Deprecated since version 0.4.1" in str(warns[0].message)

        # Test functional equivalence
        new_result = make_affine(translation, rotation)
        assert np.allclose(old_result, new_result)

    def test_shift_functions_equivalent(self):
        """Test that fourier_shift and phase_shift_interpolate are equivalent and properly deprecated."""
        # Create test signal
        x = np.linspace(0, 10, 100)
        signal = np.sin(x)
        shift = 0.5

        # Test deprecation warning
        with pytest.warns(DeprecationWarning, match="Call to deprecated function.*fourier_shift") as warns:
            old_result = fourier_shift(signal, shift)

        # Verify warning details
        assert len(warns) == 1
        assert "Deprecated since version 0.4.1" in str(warns[0].message)

        # Test functional equivalence
        new_result = phase_shift_interpolate(signal, shift)
        assert np.allclose(old_result, new_result)


def test_phase_shift_interpolate():
    """Test phase shift interpolation functionality."""
    # Create a simple signal
    x = np.linspace(0, 2 * np.pi, 100)
    signal = np.sin(x)

    # Test with default parameters
    shifted = phase_shift_interpolate(signal, 0.5)
    assert shifted.shape == signal.shape

    # Test with explicit dimension
    shifted_dim = phase_shift_interpolate(signal, 0.5, shift_dim=1)
    assert shifted_dim.shape == signal.shape

    # Test 2D array
    signal_2d = np.tile(signal, (3, 1))
    shifted_2d = phase_shift_interpolate(signal_2d, 0.5)
    assert shifted_2d.shape == signal_2d.shape

    # Test that the shift preserves signal properties
    # 1. Shape preservation
    assert shifted.shape == signal.shape

    # 2. Amplitude preservation (max absolute value should be similar)
    assert np.allclose(np.max(np.abs(signal)), np.max(np.abs(shifted)), rtol=1e-3)

    # 3. Frequency preservation (check main frequency component magnitude)
    signal_fft = np.fft.fft(signal)
    shifted_fft = np.fft.fft(shifted)

    # Get the magnitude of the main frequency component (first harmonic for sine wave)
    signal_main_freq_mag = np.abs(signal_fft[1])
    shifted_main_freq_mag = np.abs(shifted_fft[1])

    # The magnitude should be preserved within reasonable tolerance
    assert np.allclose(signal_main_freq_mag, shifted_main_freq_mag, rtol=1e-3)

    # 4. Phase shift verification
    # For a sine wave, a phase shift should result in a similar waveform
    # but shifted in time/space. We can verify this by checking the
    # correlation between the signals is high
    correlation = np.corrcoef(signal, shifted)[0, 1]
    assert abs(correlation) > 0.9  # Strong correlation should exist


@pytest.mark.parametrize(
    "start, end",
    [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ((1.0, 2.0, 3.0), (1.0, 2.0, 4.0)),
        (np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
    ],
)
def test_compute_direction_accepts_sequences(start, end):
    direction, magnitude = _compute_direction(start, end)
    expected = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    assert magnitude == pytest.approx(np.linalg.norm(expected))
    assert np.allclose(direction, expected / magnitude)


@pytest.mark.parametrize(
    "pos1, pos2, offset",
    [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None),
        ((1.0, 2.0, 3.0), (1.0, 2.0, 4.0), 0.5),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 0.25),
    ],
)
def test_compute_linear_transform_accepts_sequences(pos1, pos2, offset):
    rot, shift = compute_linear_transform(pos1, pos2, offset)
    rot_arr, shift_arr = compute_linear_transform(np.asarray(pos1, dtype=float), np.asarray(pos2, dtype=float), offset)
    assert np.allclose(rot, rot_arr)
    assert np.allclose(shift, shift_arr)
