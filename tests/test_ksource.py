import unittest

import numpy as np

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource, max_supported_frequency


class TestKSource(unittest.TestCase):
    def setUp(self):
        self.source = kSource()

    def test_p0_setter_empty_array(self):
        """Test that p0 is set to None when given an empty array"""
        self.source.p0 = np.array([])
        self.assertIsNone(self.source.p0)

    def test_p0_setter_non_empty_array(self):
        """Test that p0 is set correctly for non-empty array"""
        test_array = np.array([1.0, 2.0, 3.0])
        self.source.p0 = test_array
        np.testing.assert_array_equal(self.source.p0, test_array)

    def test_p0_setter_zero_array(self):
        """Test that p0 is set correctly for array of zeros (should not be set to None)"""
        test_array = np.zeros(5)
        self.source.p0 = test_array
        np.testing.assert_array_equal(self.source.p0, test_array)

    def test_is_p0_empty(self):
        """Test the is_p0_empty method"""
        # Test with None
        self.assertTrue(self.source.is_p0_empty())

        # Test with empty array
        self.source.p0 = np.array([])
        self.assertTrue(self.source.is_p0_empty())

        # Test with non-empty array
        self.source.p0 = np.array([1.0, 2.0])
        self.assertFalse(self.source.is_p0_empty())

        # Test with zero array
        self.source.p0 = np.zeros(5)
        self.assertTrue(self.source.is_p0_empty())

    def _grid(self):
        kgrid = kWaveGrid([8, 8], [1e-4, 1e-4])
        kgrid.makeTime(1500)
        return kgrid

    def test_validate_binary_velocity_mask(self):
        kgrid = self._grid()
        self.source.u_mask = np.zeros((8, 8))
        self.source.u_mask[1, 1] = 1
        self.source.u_mask[2, 2] = 1
        self.source.ux = np.ones((2, 4))
        self.source.validate(kgrid)

        self.source.ux = np.ones((3, 4))
        with self.assertRaises(ValueError):
            self.source.validate(kgrid)

    def test_validate_labelled_velocity_mask_not_implemented(self):
        kgrid = self._grid()
        self.source.u_mask = np.zeros((8, 8))
        self.source.u_mask[1, 1] = 1
        self.source.u_mask[2, 2] = 2
        self.source.ux = np.ones((2, 4))
        with self.assertRaises(NotImplementedError):
            self.source.validate(kgrid)

    def test_validate_stress_source_not_implemented(self):
        kgrid = self._grid()
        self.source.s_mask = np.zeros((8, 8))
        self.source.s_mask[0, 0] = 1
        self.source.sxx = np.ones((1, 4))
        with self.assertRaises(NotImplementedError):
            self.source.validate(kgrid)

    def _frequency_ref_source(self, kgrid, kind, frequency_ref):
        source = kSource()
        if kind == "p":
            source.p_mask = np.zeros((8, 8))
            source.p_mask[1, 1] = 1
            source.p = np.ones((1, int(kgrid.Nt)))
            source.p_frequency_ref = frequency_ref
        else:
            source.u_mask = np.zeros((8, 8))
            source.u_mask[1, 1] = 1
            source.ux = np.ones((1, int(kgrid.Nt)))
            source.u_frequency_ref = frequency_ref
        return source

    def test_frequency_ref_requires_medium(self):
        kgrid = self._grid()
        f_max = max_supported_frequency(kgrid, kWaveMedium(sound_speed=1500))
        for kind in ("p", "u"):
            with self.assertRaises(ValueError):
                self._frequency_ref_source(kgrid, kind, f_max).validate(kgrid)

    def test_frequency_ref_at_limit_passes(self):
        kgrid = self._grid()
        medium = kWaveMedium(sound_speed=1500)
        f_max = max_supported_frequency(kgrid, medium)
        for kind in ("p", "u"):
            source = self._frequency_ref_source(kgrid, kind, f_max)
            source.validate(kgrid, medium)
            self.assertEqual(source.p_mode if kind == "p" else source.u_mode, "additive-no-correction")

    def test_frequency_ref_above_limit_raises(self):
        kgrid = self._grid()
        medium = kWaveMedium(sound_speed=1500)
        f_max = max_supported_frequency(kgrid, medium)
        for kind in ("p", "u"):
            with self.assertRaises(ValueError):
                self._frequency_ref_source(kgrid, kind, f_max * 1.01).validate(kgrid, medium)

    def test_frequency_ref_heterogeneous_uses_min_sound_speed(self):
        kgrid = self._grid()
        medium = kWaveMedium(sound_speed=1500)
        hetero = kWaveMedium(sound_speed=np.array([1400.0, 1600.0]))
        f_max = max_supported_frequency(kgrid, medium)
        f_max_min = max_supported_frequency(kgrid, hetero)
        self.assertLess(f_max_min, f_max)
        for kind in ("p", "u"):
            self._frequency_ref_source(kgrid, kind, f_max_min).validate(kgrid, hetero)
            with self.assertRaises(ValueError):
                self._frequency_ref_source(kgrid, kind, f_max).validate(kgrid, hetero)
