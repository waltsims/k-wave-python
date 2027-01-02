"""Standalone transmit delay calculations for ultrasound arrays."""

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike


def _to_real_float_array(array_like: ArrayLike, name: str) -> np.ndarray:
    raw = np.asarray(array_like)
    if np.iscomplexobj(raw) or raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must contain only real numeric values.")
    return raw.astype(float, copy=False)


def _validate_points(array_like: ArrayLike, name: str, expected_dim: Optional[int] = None) -> np.ndarray:
    arr = _to_real_float_array(array_like, name)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array of shape (n, dim), got shape {arr.shape}.")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(f"{name} must have {expected_dim} coordinates per row, got {arr.shape[1]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _validate_transmits(array_like: ArrayLike, name: str, dim: int) -> tuple[np.ndarray, bool]:
    arr = _to_real_float_array(array_like, name)
    if arr.ndim == 1:
        single = True
        arr = arr[np.newaxis, :]
    elif arr.ndim == 2:
        single = False
    else:
        raise ValueError(f"{name} must have shape (dim,) or (n_transmits, dim), got shape {arr.shape}.")
    arr = _validate_points(arr, name, expected_dim=dim)
    return arr, single


def _validate_sound_speed(sound_speed: float) -> float:
    if isinstance(sound_speed, (bool, np.bool_, str, bytes)):
        raise ValueError(f"sound_speed must be a positive finite scalar, got {sound_speed!r}.")
    c_arr = np.asarray(sound_speed)
    if c_arr.ndim != 0 or c_arr.dtype == np.bool_ or np.iscomplexobj(c_arr) or c_arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"sound_speed must be a positive finite scalar, got {sound_speed!r}.")
    c0 = float(c_arr)
    if not np.isfinite(c0) or c0 <= 0.0:
        raise ValueError(f"sound_speed must be a positive finite scalar, got {sound_speed!r}.")
    return c0


def transmit_delays(
    centers: ArrayLike,
    sound_speed: float,
    *,
    focus: Optional[ArrayLike] = None,
    direction: Optional[ArrayLike] = None,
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
            independently. For ``direction``, this keeps the coordinate origin
            ``r = 0`` on a common timing reference across angles (so uncentered arrays
            shift each row by ``r0 . u / c``). For ``focus`` at varying depths, it
            aligns rows to a common focal arrival time ``max(norm(focus - r)) / c``.

    Returns:
        Delay table in seconds as a float64 NumPy array: shape ``(N,)`` when a single
        ``focus``/``direction`` is supplied, or ``(n_transmits, N)`` for multiple
        transmissions.

    Raises:
        ValueError: If inputs have invalid shapes/types/values, if both or neither of
            ``focus`` and ``direction`` are provided, if ``sound_speed`` is not a
            positive finite real scalar, if a ``direction`` vector has zero norm, or
            if computed delays overflow to non-finite values.
    """
    centers_arr = _validate_points(centers, "centers")
    dim = centers_arr.shape[1]
    c0 = _validate_sound_speed(sound_speed)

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
        row_max = np.max(np.abs(dir_arr), axis=1, keepdims=True)
        if np.any(row_max == 0.0):
            raise ValueError("direction vector(s) must have non-zero norm.")
        scaled = dir_arr / row_max
        unit_dirs = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
        # Far-field limit of norm(F * u - r) / c - F / c is -(r @ u) / c;
        # negating gives firing order (trailing elements fire first).
        path_offsets = -(unit_dirs @ centers_arr.T) / c0
        raw_delays = -path_offsets

    if not np.all(np.isfinite(raw_delays)):
        raise ValueError("Computed transmit delays overflowed to non-finite values.")

    if common_offset:
        delays = raw_delays - np.min(raw_delays)
    else:
        delays = raw_delays - np.min(raw_delays, axis=1, keepdims=True)

    if not np.all(np.isfinite(delays)):
        raise ValueError("Computed transmit delays overflowed finite float64 bounds.")

    return delays[0] if single else delays
