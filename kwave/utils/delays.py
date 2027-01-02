"""Standalone transmit delay calculations for ultrasound arrays."""

from typing import Optional

import numpy as np


def _validate_points(array_like: np.ndarray, name: str, expected_dim: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(array_like, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array of shape (n, dim), got shape {arr.shape}.")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(f"{name} must have {expected_dim} coordinates per row, got {arr.shape[1]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _validate_transmits(array_like: np.ndarray, name: str, dim: int) -> tuple[np.ndarray, bool]:
    arr = np.asarray(array_like, dtype=float)
    if arr.ndim == 1:
        single = True
        arr = arr[np.newaxis, :]
    elif arr.ndim == 2:
        single = False
    else:
        raise ValueError(f"{name} must have shape (dim,) or (n_transmits, dim), got shape {arr.shape}.")
    arr = _validate_points(arr, name, expected_dim=dim)
    return arr, single


def transmit_delays(
    centers: np.ndarray,
    sound_speed: float,
    *,
    focus: Optional[np.ndarray] = None,
    direction: Optional[np.ndarray] = None,
    common_offset: bool = False,
) -> np.ndarray:
    """Compute transmit firing delays in seconds for focusing or plane-wave steering.

    Returns non-negative firing delays where the earliest-firing element is ``0.0``
    and larger values fire later (matching the relative sign convention of
    :attr:`kwave.ktransducer.NotATransducer.beamforming_delays`). To convert to the
    signal-advance convention used by :meth:`kwave.ktransducer.NotATransducer.delay_mask`
    (which negates ``beamforming_delays`` so larger values fire earlier), negate the
    returned delays and shift so the minimum is ``0.0``.

    For element positions returned by
    :meth:`kwave.utils.kwave_array.kWaveArray.get_element_positions` (shape ``(dim, N)``),
    pass ``array.get_element_positions().T``.

    Args:
        centers: Element center coordinates in meters with shape ``(N, dim)``.
        sound_speed: Positive finite sound speed in m/s.
        focus: Focal point(s) in meters with shape ``(dim,)`` for a single transmit
            or ``(n_transmits, dim)`` for multiple transmits. Mutually exclusive
            with ``direction``.
        direction: Propagation direction vector(s) for a steered plane wave with
            shape ``(dim,)`` or ``(n_transmits, dim)``. Normalized internally;
            zero-norm vectors raise ``ValueError``. Mutually exclusive with ``focus``.
        common_offset: When ``True`` for multiple transmissions, subtract a single
            global minimum across all transmissions instead of normalizing each row
            independently (explicit alternative to ``steering_angle_max``).

    Returns:
        Delay table in seconds as a float64 NumPy array: shape ``(N,)`` when a single
        ``focus``/``direction`` is supplied, or ``(n_transmits, N)`` for multiple
        transmissions.

    Raises:
        ValueError: If inputs have invalid shapes/values, if both or neither of
            ``focus`` and ``direction`` are provided, if ``sound_speed`` is not a
            positive finite scalar, or if a ``direction`` vector has zero norm.
    """
    centers_arr = _validate_points(centers, "centers")
    dim = centers_arr.shape[1]

    if isinstance(sound_speed, bool) or np.ndim(sound_speed) != 0:
        raise ValueError("sound_speed must be a positive finite scalar.")
    c0 = float(sound_speed)
    if not np.isfinite(c0) or c0 <= 0.0:
        raise ValueError(f"sound_speed must be a positive finite scalar, got {sound_speed!r}.")

    if (focus is None) == (direction is None):
        raise ValueError("Exactly one of 'focus' or 'direction' must be provided.")

    if focus is not None:
        focus_arr, single = _validate_transmits(focus, "focus", dim)
        # Arrival travel time from each element to each focal point [s].
        paths = np.linalg.norm(focus_arr[:, np.newaxis, :] - centers_arr[np.newaxis, :, :], axis=2) / c0
        # Farthest element fires first (largest path -> smallest firing delay).
        raw_delays = -paths
    else:
        assert direction is not None
        dir_arr, single = _validate_transmits(direction, "direction", dim)
        norms = np.linalg.norm(dir_arr, axis=1, keepdims=True)
        if np.any(norms == 0.0):
            raise ValueError("direction vector(s) must have non-zero norm.")
        unit_dirs = dir_arr / norms
        # Far-field limit of norm(F * u - r) / c - F / c is -(r @ u) / c;
        # negating gives firing order (trailing elements fire first).
        arrival_offsets = -(unit_dirs @ centers_arr.T) / c0
        raw_delays = -arrival_offsets

    if common_offset:
        delays = raw_delays - np.min(raw_delays)
    else:
        delays = raw_delays - np.min(raw_delays, axis=1, keepdims=True)

    return delays[0] if single else delays
