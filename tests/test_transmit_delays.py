"""Unit tests for standalone transmit delay calculations."""

import numpy as np
import pytest

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.ktransducer import NotATransducer, kWaveTransducerSimple
from kwave.utils.delays import transmit_delays
from kwave.utils.dotdictionary import dotdict


def _make_flat_linear_transducer(
    *,
    num_elements: int = 32,
    element_width: int = 1,
    element_spacing: int = 1,
    element_length: int = 12,
    sound_speed: float = 1540.0,
    focus_distance: float = 20e-3,
    steering_angle: float = 0.0,
    steering_angle_max: float | None = None,
):
    grid_size = Vector([64, 96, 32])
    dx = 0.25e-3
    kgrid = kWaveGrid(grid_size, Vector([dx, dx, dx]))
    kgrid.makeTime(sound_speed, t_end=20e-6)

    total_width = num_elements * element_width + (num_elements - 1) * element_spacing
    tr_cfg = dotdict(
        number_elements=num_elements,
        element_width=element_width,
        element_length=element_length,
        element_spacing=element_spacing,
        position=[1, (grid_size.y - total_width) // 2, (grid_size.z - element_length) // 2],
        radius=float("inf"),
    )
    transducer = kWaveTransducerSimple(kgrid, **tr_cfg)

    nt_cfg = dotdict(
        active_elements=np.ones((num_elements, 1)),
        focus_distance=focus_distance,
        elevation_focus_distance=float("inf"),
        sound_speed=sound_speed,
        steering_angle=steering_angle,
        input_signal=np.zeros((1, kgrid.Nt)),
    )
    if steering_angle_max is not None:
        nt_cfg.steering_angle_max = steering_angle_max
    not_transducer = NotATransducer(transducer, kgrid, **nt_cfg)

    element_idx = np.arange(-(num_elements - 1) / 2, (num_elements + 1) / 2)
    centers = np.column_stack(
        [
            np.zeros(num_elements),
            element_idx * transducer.element_pitch,
            np.zeros(num_elements),
        ]
    )
    return kgrid, transducer, not_transducer, centers


@pytest.mark.parametrize(
    "focus_distance,steering_angle",
    [
        (20e-3, 0.0),
        (25e-3, 15.0),
        (18e-3, -22.5),
    ],
)
def test_focused_matches_not_a_transducer_and_delay_mask(focus_distance, steering_angle):
    sound_speed = 1540.0
    kgrid, _, not_transducer, centers = _make_flat_linear_transducer(
        sound_speed=sound_speed,
        focus_distance=focus_distance,
        steering_angle=steering_angle,
    )
    theta = np.radians(steering_angle)
    focus = np.array([focus_distance * np.cos(theta), focus_distance * np.sin(theta), 0.0])

    delays = transmit_delays(centers, sound_speed, focus=focus)
    assert delays.shape == (centers.shape[0],)
    assert np.isclose(delays.min(), 0.0)
    assert np.all(delays >= 0.0)

    legacy_samples = not_transducer.beamforming_delays
    legacy_rel_sec = (legacy_samples - legacy_samples.min()) * kgrid.dt
    assert np.allclose(delays, legacy_rel_sec, atol=kgrid.dt)

    # delay_mask uses -self.beamforming_delays (advance convention: larger fires earlier)
    dm = not_transducer.delay_mask(mode=3)
    active_mask = not_transducer.indexed_active_elements_mask
    mask_delays = np.array([dm[active_mask == idx + 1][0] for idx in range(centers.shape[0])], dtype=float)
    mask_rel_sec = (mask_delays - mask_delays.min()) * kgrid.dt
    expected_advance = (-delays) - (-delays).min()
    assert np.allclose(expected_advance, mask_rel_sec, atol=kgrid.dt)


@pytest.mark.parametrize("steering_angle", [0.0, 20.0, -30.0])
def test_steered_plane_wave_matches_not_a_transducer_and_delay_mask(steering_angle):
    sound_speed = 1500.0
    kgrid, _, not_transducer, centers = _make_flat_linear_transducer(
        sound_speed=sound_speed,
        focus_distance=float("inf"),
        steering_angle=steering_angle,
    )
    theta = np.radians(steering_angle)
    direction = np.array([np.cos(theta), np.sin(theta), 0.0])

    # Unnormalized direction should yield identical delays
    delays = transmit_delays(centers, sound_speed, direction=direction)
    delays_scaled = transmit_delays(centers, sound_speed, direction=3.5 * direction)
    assert np.allclose(delays, delays_scaled)
    assert np.isclose(delays.min(), 0.0)

    legacy_samples = not_transducer.beamforming_delays
    legacy_rel_sec = (legacy_samples - legacy_samples.min()) * kgrid.dt
    assert np.allclose(delays, legacy_rel_sec, atol=kgrid.dt)

    dm = not_transducer.delay_mask(mode=3)
    active_mask = not_transducer.indexed_active_elements_mask
    mask_delays = np.array([dm[active_mask == idx + 1][0] for idx in range(centers.shape[0])], dtype=float)
    mask_rel_sec = (mask_delays - mask_delays.min()) * kgrid.dt
    expected_advance = (-delays) - (-delays).min()
    assert np.allclose(expected_advance, mask_rel_sec, atol=kgrid.dt)


def test_steered_plane_wave_matches_far_field_focus_limit():
    sound_speed = 1540.0
    y = np.linspace(-10e-3, 10e-3, 21)
    centers = np.column_stack([np.zeros_like(y), y, np.zeros_like(y)])
    theta = np.radians(25.0)
    direction = np.array([np.cos(theta), np.sin(theta), 0.0])

    steered = transmit_delays(centers, sound_speed, direction=direction)
    far_focused = transmit_delays(centers, sound_speed, focus=1e6 * direction)
    assert np.allclose(steered, far_focused, atol=1e-12)


def test_extreme_direction_magnitudes_and_overflow_guards():
    centers = np.array([[0.0, -1e-3, 0.0], [0.0, 0.0, 0.0], [0.0, 1e-3, 0.0]])
    ref = transmit_delays(centers, 1540.0, direction=[1.0, 1.0, 0.0])
    huge = transmit_delays(centers, 1540.0, direction=[1e200, 1e200, 0.0])
    tiny = transmit_delays(centers, 1540.0, direction=[1e-200, 1e-200, 0.0])
    assert np.allclose(huge, ref, atol=1e-15)
    assert np.allclose(tiny, ref, atol=1e-15)

    # Single element and 2D single-transmit shape handling
    single_el = transmit_delays([[0.0, 2e-3]], 1500.0, direction=[[1.0, 0.0]])
    assert single_el.shape == (1, 1)
    assert single_el[0, 0] == 0.0

    with pytest.raises(ValueError, match="non-finite"):
        transmit_delays(centers, 1e-320, focus=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-finite"):
        transmit_delays(centers, 1540.0, focus=[1e308, 0.0, 0.0])


@pytest.mark.parametrize("common_offset", [False, True])
def test_post_normalization_overflow_raises(common_offset):
    with pytest.raises(ValueError, match="overflowed finite float64 bounds"):
        transmit_delays(
            [[-1e308, 0.0], [1e308, 0.0]],
            1.0,
            direction=[1.0, 0.0],
            common_offset=common_offset,
        )
    with pytest.raises(ValueError, match="overflowed finite float64 bounds"):
        transmit_delays(
            [[-1.0, 0.0], [1.0, 0.0]],
            1e-308,
            direction=[1.0, 0.0],
            common_offset=common_offset,
        )


def test_multi_transmit_per_row_and_common_offset():
    sound_speed = 1500.0
    y = np.linspace(-5e-3, 5e-3, 11)
    centers = np.column_stack([np.zeros_like(y), y])
    angles = np.radians([-20.0, 0.0, 30.0])
    directions = np.column_stack([np.cos(angles), np.sin(angles)])

    per_row = transmit_delays(centers, sound_speed, direction=directions, common_offset=False)
    shared = transmit_delays(centers, sound_speed, direction=directions, common_offset=True)

    assert per_row.shape == (3, 11)
    assert shared.shape == (3, 11)
    assert np.allclose(per_row.min(axis=1), 0.0)
    assert np.isclose(shared.min(), 0.0)
    # Row 1 (0 deg) is shifted up by the common offset set by the widest angle (30 deg)
    expected_offset = np.max(np.abs(y)) * np.sin(np.radians(30.0)) / sound_speed
    assert np.allclose(shared[1], expected_offset)
    # Relative intra-row differences are preserved under common_offset
    for i in range(3):
        assert np.allclose(shared[i] - shared[i].min(), per_row[i])

    # Multi-transmit focused table with common_offset
    foci = np.array([[20e-3, -5e-3], [20e-3, 0.0], [30e-3, 5e-3]])
    f_per = transmit_delays(centers, sound_speed, focus=foci, common_offset=False)
    f_shared = transmit_delays(centers, sound_speed, focus=foci, common_offset=True)
    assert f_per.shape == (3, 11)
    assert f_shared.shape == (3, 11)
    assert np.allclose(f_per.min(axis=1), 0.0)
    assert np.isclose(f_shared.min(), 0.0)
    for i in range(3):
        assert np.allclose(f_shared[i] - f_shared[i].min(), f_per[i])


def test_validation_errors():
    centers = np.array([[0.0, -1e-3, 0.0], [0.0, 0.0, 0.0], [0.0, 1e-3, 0.0]])

    with pytest.raises(ValueError, match="Exactly one"):
        transmit_delays(centers, 1540.0)
    with pytest.raises(ValueError, match="Exactly one"):
        transmit_delays(centers, 1540.0, focus=[20e-3, 0.0, 0.0], direction=[1.0, 0.0, 0.0])

    for bad_c in (0.0, -1500.0, np.nan, np.inf, True, np.bool_(True), "1540", None, 1540 + 0j, [1500.0]):
        with pytest.raises(ValueError, match="sound_speed"):
            transmit_delays(centers, bad_c, direction=[1.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="real numeric"):
        transmit_delays(np.array([[0.0, 1.0 + 1j, 0.0]]), 1540.0, direction=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="real numeric"):
        transmit_delays(centers, 1540.0, focus=[20e-3 + 1j, 0.0, 0.0])

    with pytest.raises(ValueError, match="non-zero norm"):
        transmit_delays(centers, 1540.0, direction=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="centers"):
        transmit_delays(np.array([0.0, 1.0, 2.0]), 1540.0, direction=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="centers"):
        transmit_delays(np.empty((0, 3)), 1540.0, direction=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="3 coordinates"):
        transmit_delays(centers, 1540.0, focus=[20e-3, 0.0])
    with pytest.raises(ValueError, match="finite"):
        transmit_delays(centers, 1540.0, focus=[np.nan, 0.0, 0.0])
