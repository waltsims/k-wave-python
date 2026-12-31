import unittest

import numpy as np

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kWaveSimulation import cuboid_slices, kWaveSimulation
from kwave.options.simulation_options import SimulationOptions


class TestCuboidSensorMask(unittest.TestCase):
    def test_2d_cuboid_indices_match_matlab_inclusive_corners(self):
        N = [32, 32]
        kgrid = kWaveGrid(N, [1e-4, 1e-4])
        kgrid.makeTime(1500)
        source = kSource()
        source.p0 = np.zeros(N)
        source.p0[8, 8] = 1
        corners = np.array([[5], [6], [10], [12]])
        sensor = kSensor(mask=corners)
        options = SimulationOptions(pml_inside=True, pml_size=4, smooth_p0=False)
        sim = kWaveSimulation(kgrid, source, sensor, kWaveMedium(sound_speed=1500), options)
        sim.input_checking("kspaceFirstOrder2D")

        expected = np.zeros(N, dtype=bool)
        expected[4:10, 5:12] = True
        np.testing.assert_array_equal(sim.sensor.mask.astype(bool), expected)
        self.assertEqual(np.size(sim.sensor_mask_index), 42)

    def test_unequal_cuboids_concatenate_indices(self):
        N = [32, 32]
        kgrid = kWaveGrid(N, [1e-4, 1e-4])
        kgrid.makeTime(1500)
        source = kSource()
        source.p0 = np.zeros(N)
        source.p0[8, 8] = 1
        corners = np.array([[5, 20], [6, 21], [10, 22], [12, 23]])
        sensor = kSensor(mask=corners)
        options = SimulationOptions(pml_inside=True, pml_size=4, smooth_p0=False)
        sim = kWaveSimulation(kgrid, source, sensor, kWaveMedium(sound_speed=1500), options)
        sim.input_checking("kspaceFirstOrder2D")
        self.assertEqual(sim.sensor_mask_index.shape, (42 + 9, 1))

    def test_binary_mask_on_nx4_grid_is_not_cuboid(self):
        N = [4, 64]
        kgrid = kWaveGrid(N, [1e-4, 1e-4])
        kgrid.makeTime(1500)
        source = kSource()
        source.p0 = np.zeros(N)
        source.p0[1, 4] = 1
        mask = np.zeros(N)
        mask[2, 8] = 1
        sensor = kSensor(mask=mask)
        options = SimulationOptions(pml_inside=True, pml_size=1, smooth_p0=False)
        sim = kWaveSimulation(kgrid, source, sensor, kWaveMedium(sound_speed=1500), options)
        self.assertFalse(sim.cuboid_corners)
        sim.input_checking("kspaceFirstOrder2D")
        self.assertEqual(np.size(sim.sensor_mask_index), 1)

    def test_3d_cuboid_indices_match_matlab_inclusive_corners(self):
        N = [16, 16, 16]
        kgrid = kWaveGrid(N, [1e-4, 1e-4, 1e-4])
        kgrid.makeTime(1500)
        source = kSource()
        source.p0 = np.zeros(N)
        source.p0[4, 4, 4] = 1
        corners = np.array([[2], [3], [4], [5], [6], [7]])
        sensor = kSensor(mask=corners)
        options = SimulationOptions(pml_inside=True, pml_size=2, smooth_p0=False)
        sim = kWaveSimulation(kgrid, source, sensor, kWaveMedium(sound_speed=1500), options)
        sim.input_checking("kspaceFirstOrder3D")

        expected = np.zeros(N, dtype=bool)
        expected[1:5, 2:6, 3:7] = True
        np.testing.assert_array_equal(sim.sensor.mask.astype(bool), expected)
        self.assertEqual(sim.sensor_mask_index.shape, (64, 1))

    def test_cuboid_slices_are_matlab_inclusive(self):
        self.assertEqual(cuboid_slices([2, 4], 1), (slice(1, 4),))
        self.assertEqual(cuboid_slices([2, 3, 4, 5], 2), (slice(1, 4), slice(2, 5)))
        self.assertEqual(cuboid_slices([2, 3, 4, 5, 6, 7], 3), (slice(1, 5), slice(2, 6), slice(3, 7)))

    def test_missing_sensor_mask_is_not_cuboid(self):
        kgrid = kWaveGrid([8, 8], [1e-4, 1e-4])
        sim = kWaveSimulation(kgrid, kSource(), kSensor(), kWaveMedium(sound_speed=1500), SimulationOptions())
        self.assertFalse(sim.cuboid_corners)
