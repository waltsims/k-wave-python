import logging
import os
import typing
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from kwave.kgrid import kWaveGrid
from kwave.utils.conversion import grid2cart
from tests.matlab_test_data_collectors.python_testers.utils.record_reader import TestRecordReader


class kGridMock(Mock):
    @property
    def __class__(self) -> type:
        return kWaveGrid

    def set_props(self, props):
        self.kprops = props

    def __getattr__(self, name: str) -> typing.Any:
        if name in self.kprops.keys():
            return self.kprops[name]
        return super().__getattr__(name)


def _f_to_c_perm(mask):
    mask = np.asarray(mask) != 0
    f_coords = np.stack(np.unravel_index(np.flatnonzero(mask.ravel(order="F")), mask.shape, order="F"), axis=1)
    c_coords = np.stack(np.unravel_index(np.flatnonzero(mask.ravel(order="C")), mask.shape, order="C"), axis=1)
    lookup = {tuple(coord): i for i, coord in enumerate(f_coords)}
    return np.array([lookup[tuple(coord)] for coord in c_coords])


def test_grid2cart():
    collected_values_file = os.path.join(Path(__file__).parent, "collectedValues/grid2cart.mat")
    record_reader = TestRecordReader(collected_values_file)

    for i in range(int(record_reader._total_steps)):
        kgrid = kGridMock()
        kgrid_props = dict(record_reader.expected_value_of("kgrid"))
        kgrid_props["dim"] = int(kgrid_props["dim"])
        kgrid.set_props(kgrid_props)
        grid_data = np.asarray(record_reader.expected_value_of("grid_data")).astype(bool)
        expected_cart_data = record_reader.expected_value_of("cart_data")
        expected_order_index = np.ravel(record_reader.expected_value_of("order_index")).astype(int)

        cart_data, order_index = grid2cart(kgrid, grid_data)
        cart_data = np.asarray(cart_data)
        if cart_data.ndim == 1:
            cart_data = cart_data[:, None]
        perm = _f_to_c_perm(grid_data)
        expected_cart_data = np.asarray(expected_cart_data)
        if expected_cart_data.ndim == 1:
            expected_cart_data = expected_cart_data[:, None]
        expected_cart_data = expected_cart_data[:, perm]
        expected_order_index = expected_order_index[perm]

        py_order_index = np.ravel_multi_index(tuple(np.asarray(order_index).T), np.asarray(grid_data).shape, order="F") + 1

        assert np.allclose(expected_cart_data, cart_data), f"Failed on example {i}"
        assert np.array_equal(expected_order_index, py_order_index), f"Failed on example {i}"
        record_reader.increment()

    logging.log(logging.INFO, "grid2cart(..) works as expected!")


if __name__ == "__main__":
    test_grid2cart()
