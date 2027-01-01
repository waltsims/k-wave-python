import numpy as np
import pytest

from kwave.utils.mapgen import make_cart_bowl, make_cart_disc

POS = np.array([0.0, 0.0, 0.0])
FOCUS = np.array([0.0, 0.0, 1.0])


@pytest.mark.parametrize("num_points", [2, 20, 50])
def test_make_cart_bowl_infinite_radius_matches_disc(num_points):
    diameter = 0.02
    bowl = make_cart_bowl(POS, np.inf, diameter, FOCUS, num_points)
    disc = make_cart_disc(POS, diameter / 2, FOCUS, num_points)
    assert bowl.ndim == 2
    assert np.array_equal(bowl, np.reshape(disc, (3, -1)))


TRANSLATED = np.array([1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    "disc_pos, focus_pos, coincident",
    [
        (POS, POS, True),
        (POS, POS + 1e-13, True),
        (POS, [1e-9, 0.0, 0.0], True),
        (TRANSLATED, TRANSLATED, True),
        (TRANSLATED, TRANSLATED + [0.0, 0.0, 1e-6], False),
    ],
)
def test_make_cart_disc_coincident_focus(disc_pos, focus_pos, coincident):
    if coincident:
        with pytest.raises(ValueError, match="focus_pos"):
            make_cart_disc(disc_pos, 0.01, focus_pos, 20)
    else:
        disc = make_cart_disc(disc_pos, 0.01, focus_pos, 20)
        assert disc.shape[0] == 3


def test_make_cart_disc_distinct_focus():
    disc = make_cart_disc(POS, 0.01, FOCUS, 20)
    assert disc.shape[0] == 3


def test_make_cart_disc_orients_toward_short_focus_offset():
    disc = make_cart_disc(POS, 0.01, [1e-6, 0.0, 0.0], 20)
    assert np.allclose(disc[0], 0)
