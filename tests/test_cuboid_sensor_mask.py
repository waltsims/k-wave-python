import unittest

import numpy as np

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kWaveSimulation import cuboid_slices, kWaveSimulation
from kwave.options.simulation_options import SimulationOptions


def _sim(N, mask, pml_size=4):
    kgrid = kWaveGrid(N, [1e-4] * len(N))
    kgrid.makeTime(1500)
    source = kSource()
    source.p0 = np.zeros(N)
    source.p0.flat[0] = 1
    options = SimulationOptions(pml_inside=True, pml_size=pml_size, smooth_p0=False)
    return kWaveSimulation(kgrid, source, kSensor(mask=mask), kWaveMedium(sound_speed=1500), options)


class TestCuboidSensorMask(unittest.TestCase):
    def test_2d_inclusive_corners(self):
        sim = _sim([32, 32], np.array([[5], [6], [10], [12]]))
        sim.input_checking("kspaceFirstOrder2D")
        expected = np.zeros((32, 32), dtype=bool)
        expected[4:10, 5:12] = True
        np.testing.assert_array_equal(sim.sensor.mask.astype(bool), expected)
        self.assertEqual(np.size(sim.sensor_mask_index), 42)

    def test_unequal_cuboids(self):
        sim = _sim([32, 32], np.array([[5, 20], [6, 21], [10, 22], [12, 23]]))
        sim.input_checking("kspaceFirstOrder2D")
        self.assertEqual(sim.sensor_mask_index.shape, (51, 1))

    def test_nx4_binary_mask_is_not_cuboid(self):
        mask = np.zeros((4, 64))
        mask[2, 8] = 1
        sim = _sim([4, 64], mask, 1)
        self.assertFalse(sim.cuboid_corners)
        sim.input_checking("kspaceFirstOrder2D")
        self.assertEqual(np.size(sim.sensor_mask_index), 1)

    def test_3d_inclusive_corners(self):
        sim = _sim([16, 16, 16], np.array([[2], [3], [4], [5], [6], [7]]), 2)
        sim.input_checking("kspaceFirstOrder3D")
        expected = np.zeros((16, 16, 16), dtype=bool)
        expected[1:5, 2:6, 3:7] = True
        np.testing.assert_array_equal(sim.sensor.mask.astype(bool), expected)
        self.assertEqual(sim.sensor_mask_index.shape, (64, 1))

    def test_cuboid_slices(self):
        self.assertEqual(cuboid_slices([2, 4], 1), (slice(1, 4),))
        self.assertEqual(cuboid_slices([2, 3, 4, 5], 2), (slice(1, 4), slice(2, 5)))
        self.assertEqual(cuboid_slices([2, 3, 4, 5, 6, 7], 3), (slice(1, 5), slice(2, 6), slice(3, 7)))

    def test_missing_mask_is_not_cuboid(self):
        sim = kWaveSimulation(kWaveGrid([8, 8], [1e-4, 1e-4]), kSource(), kSensor(), kWaveMedium(sound_speed=1500), SimulationOptions())
        self.assertFalse(sim.cuboid_corners)
