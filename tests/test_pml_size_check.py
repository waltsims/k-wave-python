import unittest

import numpy as np

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kWaveSimulation import kWaveSimulation
from kwave.options.simulation_options import SimulationOptions


def _sim_3d(N, pml_size):
    kgrid = kWaveGrid(N, [1e-4] * 3)
    kgrid.makeTime(1500)
    source = kSource()
    source.p0 = np.zeros(N)
    source.p0[tuple(n // 4 for n in N)] = 1
    sensor = kSensor(mask=np.zeros(N))
    sensor.mask[tuple(n // 2 for n in N)] = 1
    options = SimulationOptions(pml_inside=True, pml_size=pml_size, smooth_p0=False)
    return kWaveSimulation(kgrid, source, sensor, kWaveMedium(sound_speed=1500), options)


class TestPmlSizeCheck(unittest.TestCase):
    def test_3d_rejects_pml_y_larger_than_half_ny(self):
        sim = _sim_3d([32, 16, 32], [4, 10, 4])
        with self.assertRaises(ValueError):
            sim.input_checking("kspaceFirstOrder3D")

    def test_3d_accepts_pml_y_when_pml_x_exceeds_half_ny(self):
        sim = _sim_3d([32, 12, 32], [8, 4, 4])
        sim.input_checking("kspaceFirstOrder3D")
