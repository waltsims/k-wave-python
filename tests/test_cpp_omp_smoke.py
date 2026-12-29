"""Tiny 2D OpenMP smoke test: backend='cpp' matches backend='python'.

Skipped unless KWAVE_CPP_SMOKE=1 so the default pytest matrix does not
require the bundled C++ binary (macOS also needs Homebrew runtime libs).
The cpp-omp-smoke workflow sets that variable.
"""

import os

import numpy as np
import pytest

import kwave
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder

pytestmark = pytest.mark.skipif(os.environ.get("KWAVE_CPP_SMOKE") != "1", reason="set KWAVE_CPP_SMOKE=1 to run the C++ OpenMP smoke test")


@pytest.mark.skipif(kwave.PLATFORM == "darwin" and kwave._darwin_unsupported, reason="macOS C++ binary is Apple Silicon only")
def test_cpp_omp_matches_python_backend():
    n, dx, dt, nt = 32, 1e-4, 2e-8, 8
    kgrid = kWaveGrid((n, n), (dx, dx))
    kgrid.setTime(nt, dt)
    source = kSource()
    source.p0 = np.zeros((n, n))
    source.p0[n // 2, n // 2] = 1.0
    sensor = kSensor(mask=np.ones((n, n), dtype=bool), record=["p", "u"])
    medium = kWaveMedium(sound_speed=1500.0)
    kwargs = dict(pml_size=4, pml_inside=True, smooth_p0=False, quiet=True)

    python = kspaceFirstOrder(kgrid, medium, source, sensor, backend="python", **kwargs)
    cpp = kspaceFirstOrder(kgrid, medium, source, sensor, backend="cpp", device="cpu", **kwargs)

    assert np.isfinite(cpp["p"]).all()
    np.testing.assert_allclose(cpp["p"], python["p"], rtol=1e-4, atol=1e-5)
    # v1.4.2 macOS/Windows OMP returned all-zero u_non_staggered; v1.4.3 must not.
    for key in ("ux", "uy"):
        assert np.isfinite(cpp[key]).all()
        assert np.max(np.abs(cpp[key])) > 0
