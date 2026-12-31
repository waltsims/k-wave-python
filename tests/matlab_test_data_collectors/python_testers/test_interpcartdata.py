import logging
import os
import typing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from kwave.kgrid import kWaveGrid
from kwave.utils.interp import interp_cart_data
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


def _matlab_rows_in_c_order(rows, mask):
    mask = np.asarray(mask) != 0
    f_coords = np.stack(np.unravel_index(np.flatnonzero(mask.ravel(order="F")), mask.shape, order="F"), axis=1)
    c_coords = np.stack(np.unravel_index(np.flatnonzero(mask.ravel(order="C")), mask.shape, order="C"), axis=1)
    lookup = {tuple(coord): i for i, coord in enumerate(f_coords)}
    return rows[np.array([lookup[tuple(coord)] for coord in c_coords])]


def test_interpcartdata():
    reader = TestRecordReader(os.path.join(Path(__file__).parent, "collectedValues/interpCartData.mat"))

    for i in range(int(reader._total_steps)):
        trbd = reader.expected_value_of("trbd")
        kgrid_props = dict(reader.expected_value_of("kgrid"))
        kgrid_props["dim"] = int(kgrid_props["dim"])
        sensor_data = reader.expected_value_of("sensor_data")
        sensor_mask = reader.expected_value_of("sensor_mask")
        binary_sensor_mask = np.asarray(reader.expected_value_of("binary_sensor_mask")).astype(bool)
        interp_method = reader.expected_value_of("interp_method")

        kgrid = kGridMock()
        kgrid.set_props(kgrid_props)

        trbd_py = interp_cart_data(
            kgrid,
            cart_sensor_data=sensor_data,
            cart_sensor_mask=sensor_mask,
            binary_sensor_mask=binary_sensor_mask,
            interp=interp_method,
        )

        assert not np.allclose(sensor_data[0], sensor_data[1]), "sensor traces should differ by phase"
        trbd = _matlab_rows_in_c_order(np.atleast_2d(trbd), binary_sensor_mask)
        assert np.allclose(trbd, trbd_py), f"{i}. interpolated values not correct with method: {interp_method}"
        reader.increment()

    logging.log(logging.INFO, "interp_cart_data(..) works as expected!")


def test_unknown_interp_method():
    with pytest.raises(ValueError):
        reader = TestRecordReader(os.path.join(Path(__file__).parent, "collectedValues/interpCartData.mat"))
        kprops = dict(reader.expected_value_of("kgrid"))
        kprops["dim"] = int(kprops["dim"])
        kgrid = kGridMock()
        kgrid.set_props(kprops)
        interp_cart_data(
            kgrid,
            cart_sensor_data=reader.expected_value_of("sensor_data"),
            cart_sensor_mask=reader.expected_value_of("sensor_mask"),
            binary_sensor_mask=np.asarray(reader.expected_value_of("binary_sensor_mask")).astype(bool),
            interp="unknown",
        )


if __name__ == "__main__":
    pytest.main([__file__])
