from pathlib import Path

import numpy as np
import pytest

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.utils.conversion import grid2cart
from tests.matlab_test_data_collectors.python_testers.utils.record_reader import TestRecordReader


def _records():
    reader = TestRecordReader(Path(__file__).parent / "collectedValues/grid2cart.mat")
    records = []
    for _ in range(int(reader._total_steps)):
        records.append({name: reader.expected_value_of(name) for name in ("kgrid", "grid_data", "cart_data", "order_index")})
        reader.increment()
    return records


def _kgrid(props):
    axes = "xyz"[: int(props["dim"])]
    return kWaveGrid(Vector([int(props[f"N{a}"]) for a in axes]), Vector([float(props[f"d{a}"]) for a in axes]))


def _matlab_to_c(mask):
    mask = np.asarray(mask) != 0
    f_coords = np.stack(np.unravel_index(np.flatnonzero(mask.ravel("F")), mask.shape, order="F"), axis=1)
    c_coords = np.argwhere(mask)
    rank = np.empty(mask.size, dtype=int)
    rank[np.ravel_multi_index(f_coords.T, mask.shape)] = np.arange(len(f_coords))
    return rank[np.ravel_multi_index(c_coords.T, mask.shape)]


@pytest.fixture(scope="module")
def records():
    return _records()


@pytest.mark.parametrize("step", range(4))
def test_grid2cart(step, records):
    record = records[step]
    grid_data = np.asarray(record["grid_data"]).astype(bool)
    cart_data, order_index = grid2cart(_kgrid(record["kgrid"]), grid_data)
    perm = _matlab_to_c(grid_data)
    expected_cart = np.atleast_2d(record["cart_data"])[:, perm]
    expected_index = np.ravel(record["order_index"]).astype(int)[perm]
    py_index = np.ravel_multi_index(np.asarray(order_index).T, grid_data.shape, order="F") + 1
    assert np.allclose(expected_cart, np.atleast_2d(cart_data))
    assert np.array_equal(expected_index, py_index)
