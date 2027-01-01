"""Unit tests for CppSimulation._resolve_binary_path."""

import stat
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave.solvers.cpp_simulation import CppSimulation


class TestPrepare:
    def test_raises_when_input_already_exists(self, tmp_path):
        # Before fix: h5py raised a cryptic ValueError('name already exists')
        # instead of a clear FileExistsError.
        (tmp_path / "kwave_input.h5").write_bytes(b"")
        sim = CppSimulation.__new__(CppSimulation)
        with pytest.raises(FileExistsError, match="already exists"):
            sim.prepare(data_path=str(tmp_path))


class TestResolveBinaryPath:
    """Tests for CppSimulation._resolve_binary_path().

    chmod is exercised separately in test_execute_makes_binary_executable
    because it lives in _execute(), not the resolver.
    """

    def test_custom_path_existing_file_is_returned(self, tmp_path):
        binary = tmp_path / "my-kwave-binary"
        binary.write_text("#!/bin/sh\n")
        resolved = CppSimulation._resolve_binary_path("cpu", binary_path=str(binary))
        assert isinstance(resolved, Path)
        assert resolved == binary

    def test_custom_path_missing_raises_file_not_found(self, tmp_path):
        missing = tmp_path / "does-not-exist"
        with pytest.raises(FileNotFoundError, match="Custom C\\+\\+ binary not found"):
            CppSimulation._resolve_binary_path("cpu", binary_path=str(missing))

    def test_custom_path_used_regardless_of_device(self, tmp_path):
        binary = tmp_path / "my-cuda-binary"
        binary.write_text("#!/bin/sh\n")
        # device="gpu" must not trigger the macOS CUDA guard when a custom path is given.
        resolved = CppSimulation._resolve_binary_path("gpu", binary_path=str(binary))
        assert resolved == binary

    def test_default_cpu_selects_omp_binary(self, tmp_path):
        omp_binary = tmp_path / "kspaceFirstOrder-OMP"
        omp_binary.write_text("#!/bin/sh\n")
        with patch("kwave.BINARY_PATH", tmp_path), patch("kwave.PLATFORM", "linux"):
            resolved = CppSimulation._resolve_binary_path("cpu")
        assert resolved.name == "kspaceFirstOrder-OMP"

    def test_default_gpu_selects_cuda_binary(self, tmp_path):
        cuda_binary = tmp_path / "kspaceFirstOrder-CUDA"
        cuda_binary.write_text("#!/bin/sh\n")
        with patch("kwave.BINARY_PATH", tmp_path), patch("kwave.PLATFORM", "linux"):
            resolved = CppSimulation._resolve_binary_path("gpu")
        assert resolved.name == "kspaceFirstOrder-CUDA"

    def test_default_missing_omp_raises_file_not_found(self, tmp_path):
        with patch("kwave.BINARY_PATH", tmp_path), patch("kwave.PLATFORM", "linux"):
            with pytest.raises(FileNotFoundError, match="pip install k-wave-data"):
                CppSimulation._resolve_binary_path("cpu")

    def test_default_missing_cuda_on_linux_raises_file_not_found(self, tmp_path):
        with patch("kwave.BINARY_PATH", tmp_path), patch("kwave.PLATFORM", "linux"):
            with pytest.raises(FileNotFoundError, match="pip install k-wave-data"):
                CppSimulation._resolve_binary_path("gpu")

    def test_default_gpu_on_macos_selects_mlx_binary(self, tmp_path):
        mlx_binary = tmp_path / "kspaceFirstOrder-MLX"
        mlx_binary.write_text("#!/bin/sh\n")
        with patch("kwave.BINARY_PATH", tmp_path), patch("kwave.PLATFORM", "darwin"):
            resolved = CppSimulation._resolve_binary_path("gpu")
        assert resolved.name == "kspaceFirstOrder-MLX"

    def test_default_gpu_on_macos_missing_mlx_raises_value_error(self, tmp_path):
        # macOS + gpu without the MLX binary (e.g. Intel Mac) must raise a ValueError pointing to device='cpu'.
        with patch("kwave.BINARY_PATH", tmp_path), patch("kwave.PLATFORM", "darwin"):
            with pytest.raises(ValueError, match="kspaceFirstOrder-MLX not found"):
                CppSimulation._resolve_binary_path("gpu")

    @pytest.mark.parametrize("device, name", [("cpu", "kspaceFirstOrder-OMP.exe"), ("gpu", "kspaceFirstOrder-CUDA.exe")])
    def test_windows_selects_exe_binary(self, tmp_path, device, name):
        (tmp_path / name).write_bytes(b"")
        with patch("kwave.BINARY_PATH", tmp_path), patch("kwave.PLATFORM", "windows"):
            resolved = CppSimulation._resolve_binary_path(device)
        assert resolved.name == name

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows does not honor Unix executable bits")
    def test_execute_makes_binary_executable(self, tmp_path, monkeypatch):
        binary = tmp_path / "kspaceFirstOrder-OMP"
        binary.write_bytes(b"")
        binary.chmod(binary.stat().st_mode & ~(stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))
        assert not (binary.stat().st_mode & stat.S_IEXEC)

        monkeypatch.setattr(CppSimulation, "_resolve_binary_path", staticmethod(lambda device, binary_path=None: binary))
        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)

        sim = CppSimulation.__new__(CppSimulation)
        sim._execute("input.h5", "output.h5", device="cpu", num_threads=None, device_num=None, quiet=False, debug=False)

        assert binary.stat().st_mode & stat.S_IEXEC


@pytest.mark.parametrize(
    "record, start, flags",
    [
        (None, 1, ["--p_raw", "-s", "1"]),
        (["p_max"], 1, ["--p_max", "-s", "1"]),
        (["p", "p_max", "p_min"], 5, ["--p_max", "--p_min", "--p_raw", "-s", "5"]),
        (["u", "ux_staggered", "uy_final"], 1, ["--u_final", "--u_non_staggered_raw", "--u_raw", "-s", "1"]),
        (["u_non_staggered"], 1, ["--u_non_staggered_raw", "-s", "1"]),
        (["ux_non_staggered", "uy_non_staggered"], 1, ["--u_non_staggered_raw", "-s", "1"]),
        (["uz_non_staggered"], 1, ["--u_non_staggered_raw", "-s", "1"]),
    ],
)
def test_record_flags(record, start, flags, monkeypatch, tmp_path):
    """Issue #809: sensor.record / record_start_index become binary output flags."""
    sensor = SimpleNamespace(mask=None, record=record, record_start_index=start)
    aliases = {"u_non_staggered", "ux_non_staggered", "uy_non_staggered", "uz_non_staggered"}
    ctx = pytest.warns(DeprecationWarning, match="deprecated aliases") if record and aliases.intersection(record) else nullcontext()
    with ctx as caught:
        sim = CppSimulation(SimpleNamespace(dim=2, Nt=9), None, None, sensor, pml_size=(2, 2), pml_alpha=(2, 2))
    if record and aliases.intersection(record):
        assert sum("deprecated aliases" in str(w.message) for w in caught) == 1
    (tmp_path / "binary").touch()  # _execute sets the exec bit, so it must be a file we own
    monkeypatch.setattr(CppSimulation, "_resolve_binary_path", staticmethod(lambda device, binary_path=None: tmp_path / "binary"))
    monkeypatch.setattr(subprocess, "run", lambda command, **kw: setattr(sim, "command", command))
    sim._execute("in.h5", "out.h5", device="cpu", num_threads=None, device_num=None, quiet=False, debug=False)
    assert sim.command[5:] == flags


@pytest.mark.parametrize("sensor, match", [(dict(record=["p", f]), f"{f}.*backend='python'") for f in ("u_max", "ux_rms", "I", "I_avg", "u_max_all")] + [(dict(record_start_index=s), "record_start_index") for s in (0, 10)])  # fmt: skip
def test_unsupported_record_raises(sensor, match):
    with pytest.raises(ValueError, match=match):
        CppSimulation(SimpleNamespace(dim=2, Nt=9), None, None, SimpleNamespace(**sensor), pml_size=(2, 2), pml_alpha=(2, 2))


@pytest.mark.parametrize("sig", [np.arange(1.0, 6.0), np.ones(1)])  # incl. a one-sample signal, expanded to (n_points, 1)
@pytest.mark.parametrize("field, mode", [(f, m) for f in ("p", "ux", "uy") for m in ("additive", "dirichlet")])
def test_source_scaled_for_binary(field, mode, sig, tmp_path):
    # The binary expects pre-scaled sources (kspaceFirstOrder_scaleSourceTerms), with c0 taken per source point (#785).
    N, (dx, dy), dt = (16, 12), (1e-4, 1.5e-4), 1e-8
    kgrid = kWaveGrid(N, (dx, dy))
    kgrid.setTime(sig.size, dt)
    c0, mask = np.full(N, 1500.0), np.zeros(N, bool)
    c0[:, 6:], mask[4, [3, 9]] = 1800.0, True  # one source point on each side of the interface
    source = kSource()
    setattr(source, f"{field[0]}_mask", mask)
    setattr(source, f"{field[0]}_mode", mode)
    setattr(source, field, sig[None])
    c = np.array([[1500.0], [1800.0]])
    additive = {"p": 2 * dt / (2 * c * dx), "ux": 2 * c * dt / dx, "uy": 2 * c * dt / dy}
    scale = additive[field] if mode == "additive" else 1 / (2 * c**2) if field == "p" else 1
    kwargs = dict(backend="cpp", save_only=True, data_path=str(tmp_path), pml_inside=True, pml_size=2)
    out = kspaceFirstOrder(kgrid, kWaveMedium(sound_speed=c0), source, kSensor(mask=mask), **kwargs)
    with h5py.File(out["input_file"]) as f:
        np.testing.assert_allclose(np.squeeze(f[f"{field}_source_input"]).T, np.squeeze(sig * scale), rtol=1e-6)
        assert f[f"{field[0]}_source_many"][()].item() == (np.size(scale) > 1)  # one row per point once expanded


@pytest.mark.parametrize("flat", [False, True])  # a C-ravelled mask is the same mask
@pytest.mark.parametrize("field", ["p", "ux"])
def test_source_rows_follow_written_index(field, flat, tmp_path):
    # One row per source point is given in C-order of the mask; the binary pairs row k with entry k of the F-order index.
    N = (8, 8)
    kgrid = kWaveGrid(N, (1e-4, 1e-4))
    kgrid.setTime(4, 1e-8)
    mask = np.zeros(N, bool)
    mask[[2, 4], [5, 3]] = True  # C-order: (2,5), (4,3); F-order: (4,3), (2,5)
    source = kSource()
    setattr(source, f"{field[0]}_mask", mask.ravel() if flat else mask)
    setattr(source, field, np.flatnonzero(mask)[:, None] * np.ones(4))  # each row holds its point's C linear index
    kwargs = dict(backend="cpp", save_only=True, data_path=str(tmp_path), pml_inside=True, pml_size=2)
    out = kspaceFirstOrder(kgrid, kWaveMedium(sound_speed=1500.0), source, kSensor(mask=mask), **kwargs)
    with h5py.File(out["input_file"]) as f:
        idx, rows = np.ravel(f[f"{field[0]}_source_index"]) - 1, np.squeeze(f[f"{field}_source_input"]).T[:, 0]
    expected = np.ravel_multi_index(np.unravel_index(idx, N, order="F"), N)
    np.testing.assert_allclose(rows / rows[0], expected / expected[0], rtol=1e-6)


def test_velocity_components_share_row_count(tmp_path):
    # The binary has a single u_source_many, so a shared series is expanded when another component is per-point.
    kgrid = kWaveGrid((8, 8), (1e-4, 1e-4))
    kgrid.setTime(4, 1e-8)
    source, mask = kSource(), np.eye(8, dtype=bool) & (np.arange(8) < 2)
    source.u_mask, source.ux, source.uy = mask, np.ones((1, 4)), np.ones((2, 1))
    kwargs = dict(backend="cpp", save_only=True, data_path=str(tmp_path), pml_inside=True, pml_size=2)
    out = kspaceFirstOrder(kgrid, kWaveMedium(sound_speed=1500.0), source, kSensor(mask=mask), **kwargs)
    with h5py.File(out["input_file"]) as f:
        assert f["ux_source_input"].shape[-1] == f["uy_source_input"].shape[-1] == 2 and f["u_source_many"][()].item() == 1


def _write_mock_velocity_output(output_file, ndim, n_sensor, Nt, grid_shape, write_fields):
    """Write synthetic velocity output mimicking the real C++ binary.

    The C++ binary writes ALL velocity components for the dimension when any velocity
    flag is passed, regardless of which specific components were requested.
    """
    axes = "xyz"[:ndim]
    with h5py.File(output_file, "w") as f:
        if "non_staggered" in write_fields:
            for i, a in enumerate(axes):
                f[f"u{a}_non_staggered"] = np.full((1, Nt, n_sensor), i + 1, dtype=np.float32)
        if "staggered" in write_fields:
            for i, a in enumerate(axes):
                f[f"u{a}"] = np.full((1, Nt, n_sensor), i + 10, dtype=np.float32)
        if "final" in write_fields:
            for i, a in enumerate(axes):
                f[f"u{a}_final"] = np.full(grid_shape[::-1], i + 100, dtype=np.float32)  # F-order on disk
        if "p" in write_fields:
            f["p"] = np.full((1, Nt, n_sensor), 100.0, dtype=np.float32)


def _run_cpp_with_mock(sim, ndim, n_sensor, Nt, grid_shape, write_fields, tmp_path):
    """Run CppSimulation.run() with mocked prepare() and _execute().

    Mocks the HDF5 I/O to avoid needing a full kgrid object, while testing
    the complete output parsing and filtering path in run().
    """
    input_file = str(tmp_path / "kwave_input.h5")
    output_file = str(tmp_path / "kwave_output.h5")

    def mock_prepare(data_path=None):
        return input_file, output_file

    def mock_execute(inp, out, **kwargs):
        _write_mock_velocity_output(out, ndim, n_sensor, Nt, grid_shape, write_fields)

    original_prepare = sim.prepare
    original_execute = sim._execute
    sim.prepare = mock_prepare
    sim._execute = mock_execute
    try:
        return sim.run(data_path=str(tmp_path))
    finally:
        sim.prepare = original_prepare
        sim._execute = original_execute


def _cpp_velocity_result(record, ndim, tmp_path):
    """Run CppSimulation.run() with mocked I/O to test velocity output filtering.

    Simulates the real C++ binary behavior: when velocity flags are passed, the binary
    writes ALL velocity components for the dimension, not just the requested ones.
    The filtering to match what was requested happens inside run().
    """
    shape, Nt = (4, 5, 3)[:ndim], 6
    kgrid = SimpleNamespace(dim=ndim, N=shape, Nt=Nt)
    sensor = SimpleNamespace(mask=np.ones(shape, dtype=bool), record=record)
    sim = CppSimulation(kgrid, None, None, sensor, pml_size=(2,) * ndim, pml_alpha=(2,) * ndim)
    n_sensor = int(np.prod(shape))

    # Determine which field types to write based on record (simulating C++ binary behavior)
    write_fields = set()
    for r in record:
        if r.startswith("u"):
            if "_staggered" in r and "_non_staggered" not in r:
                write_fields.add("staggered")
            elif "_final" in r:
                write_fields.add("final")
            else:
                write_fields.add("non_staggered")
        elif r == "p":
            write_fields.add("p")

    return _run_cpp_with_mock(sim, ndim, n_sensor, Nt, shape, write_fields, tmp_path)


@pytest.mark.parametrize(
    "record, ndim, expected",
    [
        (["u_non_staggered"], 2, ["ux_non_staggered", "uy_non_staggered"]),
        (["ux_non_staggered"], 2, ["ux_non_staggered"]),
        (["uy_non_staggered"], 2, ["uy_non_staggered"]),
        (["u", "u_non_staggered"], 2, ["ux", "uy", "ux_non_staggered", "uy_non_staggered"]),
        (["ux", "ux_non_staggered"], 2, ["ux", "ux_non_staggered"]),
        (["u_non_staggered"], 3, ["ux_non_staggered", "uy_non_staggered", "uz_non_staggered"]),
        (["uz_non_staggered"], 3, ["uz_non_staggered"]),
        (["u"], 2, ["ux", "uy"]),
    ],
)
def test_non_staggered_aliases_match_python_keys(record, ndim, expected, tmp_path):
    """MATLAB/Python u*_non_staggered aliases return the same keys on backend='cpp'."""
    aliases = {"u_non_staggered", "ux_non_staggered", "uy_non_staggered", "uz_non_staggered"}
    ctx = pytest.warns(DeprecationWarning, match="deprecated aliases") if aliases.intersection(record) else nullcontext()
    with ctx as caught:
        result = _cpp_velocity_result(record, ndim, tmp_path)
    if aliases.intersection(record):
        assert sum("deprecated aliases" in str(w.message) for w in caught) == 1
    assert sorted(result) == sorted(expected)
    for i, a in enumerate("xyz"[:ndim]):
        for key in (f"u{a}", f"u{a}_non_staggered"):
            if key in result:
                np.testing.assert_array_equal(result[key], i + 1)


def test_u_non_staggered_aliases_deprecated_cpp(tmp_path):
    """u_non_staggered aliases emit one DeprecationWarning per run on backend='cpp'."""
    kgrid = kWaveGrid((8, 8), (1e-4, 1e-4))
    kgrid.setTime(4, 1e-8)
    source, mask = kSource(), np.ones((8, 8), dtype=bool)
    source.p0 = np.zeros((8, 8))
    source.p0[4, 4] = 1.0
    sensor = kSensor(mask=mask, record=["u_non_staggered"])
    kwargs = dict(backend="cpp", save_only=True, data_path=str(tmp_path), pml_inside=True, pml_size=2, quiet=True)
    with pytest.warns(DeprecationWarning, match='use "u" / "ux" / "uy" / "uz"') as caught:
        kspaceFirstOrder(kgrid, kWaveMedium(sound_speed=1500.0), source, sensor, **kwargs)
    assert sum(issubclass(w.category, DeprecationWarning) for w in caught) == 1


@pytest.mark.parametrize(
    "record, ndim, expected",
    [
        # Single-component velocity requests (the original bug: cpp returned all components)
        (["ux"], 2, ["ux"]),
        (["uy"], 2, ["uy"]),
        (["ux"], 3, ["ux"]),
        (["uy"], 3, ["uy"]),
        (["uz"], 3, ["uz"]),
        # Multiple specific components
        (["ux", "uy"], 2, ["ux", "uy"]),
        (["ux", "uz"], 3, ["ux", "uz"]),
        # Full velocity "u" should expand to all components
        (["u"], 2, ["ux", "uy"]),
        (["u"], 3, ["ux", "uy", "uz"]),
        # Mixed velocity and pressure
        (["p", "ux"], 2, ["p", "ux"]),
        (["p", "u"], 2, ["p", "ux", "uy"]),
        # Staggered velocity single-component requests
        (["ux_staggered"], 2, ["ux_staggered"]),
        (["uy_staggered"], 2, ["uy_staggered"]),
        (["uz_staggered"], 3, ["uz_staggered"]),
        # Full staggered velocity "u_staggered" should expand to all components
        (["u_staggered"], 2, ["ux_staggered", "uy_staggered"]),
        (["u_staggered"], 3, ["ux_staggered", "uy_staggered", "uz_staggered"]),
        # Final velocity single-component requests
        (["ux_final"], 2, ["ux_final"]),
        (["uy_final"], 2, ["uy_final"]),
        (["uz_final"], 3, ["uz_final"]),
        # Full final velocity "u_final" should expand to all components
        (["u_final"], 2, ["ux_final", "uy_final"]),
        (["u_final"], 3, ["ux_final", "uy_final", "uz_final"]),
        # Mixed final and time-series
        (["ux", "ux_final"], 2, ["ux", "ux_final"]),
        (["u", "u_final"], 2, ["ux", "uy", "ux_final", "uy_final"]),
    ],
)
def test_cpp_filters_unrequested_velocity_components(record, ndim, expected, tmp_path):
    """C++ backend returns only the requested velocity components, matching Python backend.

    Regression test for parity bug where cpp backend returned all velocity components
    when only specific ones were requested (e.g. ["ux"] returned ["ux", "uy"]).

    Uses CppSimulation.run() with mocked prepare() and _execute() to test the full
    output parsing and filtering path.
    """
    shape, Nt = (4, 5, 3)[:ndim], 6
    kgrid = SimpleNamespace(dim=ndim, N=shape, Nt=Nt)
    sensor = SimpleNamespace(mask=np.ones(shape, dtype=bool), record=record)
    sim = CppSimulation(kgrid, None, None, sensor, pml_size=(2,) * ndim, pml_alpha=(2,) * ndim)
    n_sensor = int(np.prod(shape))

    # Determine which field types to write based on record (simulating C++ binary behavior)
    write_fields = set()
    for r in record:
        if r.startswith("u"):
            if "_staggered" in r and "_non_staggered" not in r:
                write_fields.add("staggered")
            elif "_final" in r:
                write_fields.add("final")
            else:
                write_fields.add("non_staggered")
        elif r == "p":
            write_fields.add("p")

    result = _run_cpp_with_mock(sim, ndim, n_sensor, Nt, shape, write_fields, tmp_path)
    assert sorted(result.keys()) == sorted(expected)
