from pathlib import Path

import numpy as np
import pytest

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.utils.interp import interp_cart_data
from tests.matlab_test_data_collectors.python_testers.utils.record_reader import TestRecordReader


def _records():
    reader = TestRecordReader(Path(__file__).parent / "collectedValues/interpCartData.mat")
    records = []
    names = ("trbd", "kgrid", "sensor_data", "sensor_mask", "binary_sensor_mask", "interp_method")
    for _ in range(int(reader._total_steps)):
        records.append({name: reader.expected_value_of(name) for name in names})
        reader.increment()
    return records


def _kgrid(props):
    axes = "xyz"[: int(props["dim"])]
    return kWaveGrid(Vector([int(props[f"N{a}"]) for a in axes]), Vector([float(props[f"d{a}"]) for a in axes]))


def _matlab_to_c(mask):
    mask = np.asarray(mask) != 0
    f_coords = np.stack(np.unravel_index(np.flatnonzero(mask.ravel("F")), mask.shape, order="F"), axis=1)
    rank = np.empty(mask.size, dtype=int)
    rank[np.ravel_multi_index(f_coords.T, mask.shape)] = np.arange(len(f_coords))
    return rank[np.ravel_multi_index(np.argwhere(mask).T, mask.shape)]


@pytest.fixture(scope="module")
def records():
    return _records()


@pytest.mark.parametrize("step", range(4))
def test_interpcartdata(step, records):
    record = records[step]
    sensor_data = record["sensor_data"]
    binary_mask = np.asarray(record["binary_sensor_mask"]).astype(bool)
    trbd_py = interp_cart_data(_kgrid(record["kgrid"]), sensor_data, record["sensor_mask"], binary_mask, record["interp_method"])
    assert not np.allclose(sensor_data[0], sensor_data[1])
    assert np.allclose(np.atleast_2d(record["trbd"])[_matlab_to_c(binary_mask)], trbd_py)


def test_unknown_interp_method(records):
    record = records[0]
    with pytest.raises(ValueError):
        interp_cart_data(
            _kgrid(record["kgrid"]),
            record["sensor_data"],
            record["sensor_mask"],
            np.asarray(record["binary_sensor_mask"]).astype(bool),
            interp="unknown",
        )
