"""Tiny OpenMP smoke tests: 2D cpp vs python, plus the axisymmetric R2R path.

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
from kwave.kspaceFirstOrderAS import kspaceFirstOrderASC
from kwave.options.simulation_execution_options import SimulationExecutionOptions
from kwave.options.simulation_options import SimulationOptions, SimulationType

pytestmark = pytest.mark.skipif(os.environ.get("KWAVE_CPP_SMOKE") != "1", reason="set KWAVE_CPP_SMOKE=1 to run the C++ OpenMP smoke test")

_VELOCITY_KEYS = ("ux", "uy", "ux_non_staggered", "uy_non_staggered")


def _assert_nonzero_velocity(data, keys=_VELOCITY_KEYS):
    for key in keys:
        field = np.asarray(data[key])
        assert np.isfinite(field).all()
        assert np.max(np.abs(field)) > 0


@pytest.mark.skipif(kwave.PLATFORM == "darwin" and kwave._darwin_unsupported, reason="macOS C++ binary is Apple Silicon only")
def test_cpp_omp_matches_python_backend():
    n, dx, dt, nt = 32, 1e-4, 2e-8, 8
    kgrid = kWaveGrid((n, n), (dx, dx))
    kgrid.setTime(nt, dt)
    source = kSource()
    source.p0 = np.zeros((n, n))
    source.p0[n // 2, n // 2] = 1.0
    sensor = kSensor(mask=np.ones((n, n), dtype=bool), record=["p", "u", "u_non_staggered"])
    medium = kWaveMedium(sound_speed=1500.0)
    kwargs = dict(pml_size=4, pml_inside=True, smooth_p0=False, quiet=True)

    python = kspaceFirstOrder(kgrid, medium, source, sensor, backend="python", **kwargs)
    cpp = kspaceFirstOrder(kgrid, medium, source, sensor, backend="cpp", device="cpu", **kwargs)

    assert np.isfinite(cpp["p"]).all()
    np.testing.assert_allclose(cpp["p"], python["p"], rtol=1e-4, atol=1e-5)
    # v1.4.2 macOS/Windows OMP returned all-zero non-staggered velocity; v1.4.3 must not.
    _assert_nonzero_velocity(cpp)


@pytest.mark.skipif(kwave.PLATFORM == "darwin" and kwave._darwin_unsupported, reason="macOS C++ binary is Apple Silicon only")
def test_cpp_omp_axisymmetric():
    # 64x32 is the smallest grid whose axisymmetric optimal PML still fits.
    # v1.4.2 macOS aborted here: "Cannot create plan 1D real-to-real FFT of kind 5 in y".
    nx, ny, dx = 64, 32, 1e-4
    kgrid = kWaveGrid((nx, ny), (dx, dx))
    kgrid.makeTime(1500)
    kgrid.setTime(8, float(kgrid.dt))
    source = kSource()
    source.p0 = np.zeros((nx, ny))
    source.p0[nx // 2, 0] = 1.0
    mask = np.zeros((nx, ny), dtype=bool)
    mask[nx // 2, :] = True
    sensor = kSensor(mask=mask, record=["p", "u", "u_non_staggered"])
    options = SimulationOptions(simulation_type=SimulationType.AXISYMMETRIC, pml_inside=True, smooth_p0=False, save_to_disk=True)
    execution = SimulationExecutionOptions(is_gpu_simulation=False, show_sim_log=False)

    out = kspaceFirstOrderASC(kgrid, source, sensor, kWaveMedium(sound_speed=1500.0, density=1000.0), options, execution)

    assert int(out["axisymmetric_flag"]) == 1
    assert np.isfinite(out["p"]).all()
    assert np.max(np.abs(out["p"])) > 0
    for key in ("ux", "uy"):
        assert np.isfinite(out[key]).all()
    # Non-staggered radial velocity is the field that went to zero on v1.4.2 macOS/Windows.
    _assert_nonzero_velocity(out, ("uy_non_staggered",))
    assert np.isfinite(out["ux_non_staggered"]).all()


@pytest.mark.skipif(kwave.PLATFORM == "darwin" and kwave._darwin_unsupported, reason="macOS C++ binary is Apple Silicon only")
def test_agent_run_cpp_cpu(tmp_path):
    from kwave.agent import run

    n, dx, dt, nt = 32, 1e-4, 2e-8, 8
    p0 = np.zeros((n, n))
    p0[n // 2, n // 2] = 1.0
    mask = np.zeros((n, n), dtype=bool)
    mask[n // 2, n // 2] = True
    config = {
        "grid": {"N": [n, n], "spacing": [dx, dx], "Nt": nt, "dt": dt},
        "medium": {"sound_speed": 1500.0},
        "source": {"p0": p0.tolist()},
        "sensor": {"mask": mask.tolist(), "record": ["p"]},
        "options": {"backend": "cpp", "device": "cpu", "pml_size": 4, "pml_inside": True, "smooth_p0": False, "num_threads": 1},
    }
    manifest = run(config, tmp_path / "agent-cpp")
    pressure = np.load(tmp_path / "agent-cpp" / "p.npy")
    assert manifest["outputs"]["p"]["shape"] == [1, nt]
    assert np.isfinite(pressure).all()
    assert np.max(np.abs(pressure)) > 0
