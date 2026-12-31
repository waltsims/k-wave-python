from pathlib import Path

import numpy as np
import pytest

from kwave.data import Vector
from kwave.utils.mapgen import make_line

GRID = Vector([11, 11])
MATLAB_REFS = Path(__file__).parent / "matlab_test_data_collectors/python_testers/collectedValues/makeLine"


def _points(line):
    return set(zip(*np.where(line)))


def test_matlab_make_line_references():
    if not MATLAB_REFS.is_dir():
        pytest.skip("MATLAB makeLine references not available")

    from scipy.io import loadmat

    for path in sorted(MATLAB_REFS.glob("*.mat")):
        recorded = loadmat(path, simplify_cells=True)
        params = recorded["params"]
        grid = Vector([int(params[0]), int(params[1])])
        start = tuple(np.asarray(params[2]).astype(int))
        if len(params) == 4:
            line = make_line(grid, start, tuple(np.asarray(params[3]).astype(int)))
        else:
            line = make_line(grid, start, angle=float(params[3]), length=int(params[4]))
        assert np.allclose(recorded["line"], line)


@pytest.mark.parametrize(
    "start, end, expected",
    [
        ((2, 6), (8, 6), {(x, 5) for x in range(1, 8)}),
        ((6, 2), (6, 8), {(5, y) for y in range(1, 8)}),
        ((2, 2), (8, 8), {(i, i) for i in range(1, 8)}),
        ((8, 6), (2, 6), {(x, 5) for x in range(1, 8)}),
        ((6, 8), (6, 2), {(5, y) for y in range(1, 8)}),
    ],
)
def test_straight_axis_and_diagonal(start, end, expected):
    assert _points(make_line(GRID, start, end)) == expected


def test_straight_steep_and_shallow():
    shallow = make_line(GRID, (2, 2), (10, 4))
    steep = make_line(GRID, (2, 2), (4, 10))
    assert shallow[1, 1] and shallow[9, 3]
    assert steep[1, 1] and steep[3, 9]
    assert shallow.sum() == 9
    assert steep.sum() == 9


def test_straight_touches_grid_edge():
    line = make_line(GRID, (1, 1), (11, 1))
    assert line[0, 0] and line[10, 0]
    assert line.sum() == 11
    line = make_line(GRID, (1, 1), (1, 11))
    assert line[0, 0] and line[0, 10]
    assert line.sum() == 11


@pytest.mark.parametrize(
    "angle, expected",
    [
        (0.0, {(5, y) for y in range(2, 6)}),
        (np.pi / 2, {(x, 5) for x in range(2, 6)}),
        (-np.pi / 2, {(x, 5) for x in range(5, 9)}),
        (np.pi, {(5, y) for y in range(5, 9)}),
        (-np.pi, {(5, y) for y in range(5, 9)}),
        (-np.pi / 4, {(5 + i, 5 - i) for i in range(4)}),
        (np.pi / 4, {(5 - i, 5 - i) for i in range(4)}),
        (3 * np.pi / 4, {(5 - i, 5 + i) for i in range(4)}),
        (-3 * np.pi / 4, {(5 + i, 5 + i) for i in range(4)}),
        (3 * np.pi, {(5, y) for y in range(5, 9)}),
    ],
)
def test_angled_cardinal_and_negative(angle, expected):
    assert _points(make_line(GRID, (6, 6), angle=angle, length=3)) == expected


def test_angled_zero_length_and_negative_length():
    start_only = {(5, 5)}
    assert _points(make_line(GRID, (6, 6), angle=0.0, length=0)) == start_only
    assert _points(make_line(GRID, (6, 6), angle=np.pi / 3, length=-4)) == start_only


def test_angled_clips_at_grid_edge():
    line = make_line(GRID, (9, 6), angle=-np.pi / 2, length=20)
    assert _points(line) == {(x, 5) for x in range(8, 11)}
    line = make_line(GRID, (6, 3), angle=0.0, length=20)
    assert _points(line) == {(5, y) for y in range(0, 3)}
    line = make_line(GRID, (3, 6), angle=np.pi / 2, length=20)
    assert _points(line) == {(x, 5) for x in range(0, 3)}
    line = make_line(GRID, (6, 9), angle=np.pi, length=20)
    assert _points(line) == {(5, y) for y in range(8, 11)}
    line = make_line(GRID, (3, 3), angle=np.pi / 4, length=20)
    assert (0, 0) in _points(line)
    line = make_line(GRID, (9, 3), angle=-np.pi / 4, length=20)
    assert (10, 0) in _points(line)
    line = make_line(GRID, (3, 9), angle=3 * np.pi / 4, length=20)
    assert _points(line) == {(2, 8), (1, 9), (0, 10)}
    line = make_line(GRID, (9, 9), angle=-3 * np.pi / 4, length=20)
    assert (10, 10) in _points(line)
    line = make_line(GRID, (11, 11), angle=-3 * np.pi / 4, length=20)
    assert _points(line) == {(10, 10)}


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"startpoint": (4, 4), "endpoint": (4, 4)}, "cannot be the same"),
        ({"startpoint": (4, 4), "endpoint": (4, 20)}, "must lie within the grid"),
        ({"startpoint": (4, 4), "endpoint": (0, 4)}, "must lie within the grid"),
        ({"startpoint": (20, 4), "endpoint": (4, 4)}, "must lie within the grid"),
        ({"startpoint": (4, -1), "endpoint": (4, 4)}, "must lie within the grid"),
    ],
)
def test_invalid_straight_inputs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_line(GRID, **kwargs)


def test_invalid_grid_shape():
    with pytest.raises(AssertionError, match="2-element"):
        make_line(Vector([11, 11, 11]), (4, 4), (6, 6))
