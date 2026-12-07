"""Release capabilities and diagnostic artifacts through the agent API."""

import copy
import errno
import json
import os
import warnings

import numpy as np
import pytest

import kwave
from kwave.agent import plan, run
from kwave.agent.cli import main
from kwave.errors import KWaveInputError


def simulation_config(ndim=2, steps=40):
    shape = (16,) * ndim
    pressure = np.zeros(shape)
    pressure[(8,) * ndim] = 1
    mask = np.zeros(shape, dtype=bool)
    mask[(8,) * ndim] = True
    mask[(5, 9) + (8,) * (ndim - 2)] = True
    mask[(9, 5) + (8,) * (ndim - 2)] = True
    return {
        "grid": {"N": list(shape), "spacing": [1e-4] * ndim, "Nt": steps, "dt": 1e-8},
        "medium": {"sound_speed": 1500, "density": 1000},
        "source": {"p0": pressure.tolist()},
        "sensor": {"mask": mask.tolist(), "record": ["p"]},
        "options": {"pml_size": 2, "smooth_p0": False},
    }


def compare_backends(config, root):
    manifests = []
    for backend in ("python", "cpp"):
        cfg = copy.deepcopy(config)
        cfg["options"]["backend"] = backend
        if backend == "cpp":
            cfg["options"]["num_threads"] = 1
        manifests.append(run(cfg, root / backend))
    assert not manifests[1]["warnings"]
    assert manifests[0]["outputs"].keys() == manifests[1]["outputs"].keys()
    for name in manifests[0]["outputs"]:
        expected = np.load(root / "python" / f"{name}.npy")
        actual = np.load(root / "cpp" / f"{name}.npy")
        assert actual.shape == expected.shape
        assert np.isfinite(actual).all()
        assert np.linalg.norm(actual - expected) <= 1e-5 * np.linalg.norm(expected) + 1e-12, name
    return manifests


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("inside,alpha", [(True, 2), (False, 0)])
def test_final_fields_cover_original_grid(tmp_path, backend, inside, alpha, request):
    if backend == "cpp":
        request.getfixturevalue("cpp_available")
    cfg = simulation_config()
    cfg["sensor"] = {"record": ["p_final"]}
    cfg["options"].update(backend=backend, pml_inside=inside, pml_alpha=alpha)
    if backend == "cpp":
        cfg["options"]["num_threads"] = 1
    assert plan(cfg)
    manifest = run(cfg, tmp_path / "run")
    assert manifest["outputs"]["p_final"]["shape"] == [16, 16]
    assert np.isfinite(np.load(tmp_path / "run/p_final.npy")).all()


def test_1d_outside_pml_aggregates_keep_all_sensor_points(tmp_path):
    pressure = np.zeros(16)
    pressure[8] = 1
    cfg = {
        "grid": {"N": [16], "spacing": [1e-4], "Nt": 40, "dt": 1e-8},
        "medium": {"sound_speed": 1500},
        "source": {"p0": pressure.tolist()},
        "sensor": {"record": ["p_max", "p_min", "p_rms"]},
        "options": {"pml_size": 2, "pml_inside": False, "smooth_p0": False},
    }
    manifest = run(cfg, tmp_path / "run")
    assert all(item["shape"] == [16] for item in manifest["outputs"].values())


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("kind", ["p", "u"])
@pytest.mark.parametrize("mode", ["additive", "dirichlet"])
def test_cpp_time_varying_sources_match_python(tmp_path, cpp_available, ndim, kind, mode):
    cfg = simulation_config(ndim, steps=80)
    cfg["grid"]["spacing"][1] = 1.5e-4
    mask = np.zeros((16,) * ndim, dtype=bool)
    mask[(7, 8) + (8,) * (ndim - 2)] = True
    mask[(8, 7) + (8,) * (ndim - 2)] = True
    t = np.arange(80) * cfg["grid"]["dt"]
    signal = np.array([np.sin(2 * np.pi * 1e6 * t), 0.7 * np.sin(2 * np.pi * 1e6 * t + 0.3)])
    amplitude = 1e5 if kind == "p" else 0.01
    cfg["source"] = {
        f"{kind}_mask": mask.tolist(),
        f"{kind}_mode": mode,
        "p" if kind == "p" else "ux": (amplitude * signal).tolist(),
    }
    compare_backends(cfg, tmp_path)


@pytest.mark.parametrize("velocity", ["u_staggered", "u"])
def test_cpp_recording_fields_and_start_match_python(tmp_path, cpp_available, velocity):
    cfg = simulation_config()
    cfg["sensor"].update(record=["p", "p_max", "p_min", "p_rms", "p_final", velocity, "u_final"], record_start_index=5)
    if velocity == "u" and kwave.PLATFORM == "windows" and kwave.BINARY_VERSION == "v1.4.2":
        cfg["options"]["backend"] = "cpp"
        with pytest.raises(KWaveInputError, match="returns zeros") as error:
            plan(cfg)
        assert error.value.field == "sensor.record"
        return
    manifests = compare_backends(cfg, tmp_path)
    assert manifests[1]["outputs"]["p"]["shape"] == [3, 36]
    assert manifests[1]["outputs"]["p_max"]["shape"] == [3]
    assert manifests[1]["outputs"]["p_final"]["shape"] == [16, 16]
    name, spatial_grid = ("ux", "pressure") if velocity == "u" else ("ux_staggered", "staggered")
    assert manifests[1]["outputs"][name]["spatial_grid"] == spatial_grid


def test_python_non_staggered_alias_has_pressure_grid_metadata(tmp_path):
    cfg = simulation_config()
    cfg["sensor"]["record"] = ["u", "u_non_staggered", "u_staggered"]
    manifest = run(cfg, tmp_path / "run")
    for axis in "xy":
        np.testing.assert_array_equal(np.load(tmp_path / f"run/u{axis}.npy"), np.load(tmp_path / f"run/u{axis}_non_staggered.npy"))
        assert manifest["outputs"][f"u{axis}_non_staggered"]["spatial_grid"] == "pressure"
        assert manifest["outputs"][f"u{axis}_staggered"]["spatial_grid"] == "staggered"


def test_unstable_run_preserves_warnings_and_all_outputs(tmp_path, capsys):
    cfg = simulation_config(steps=160)
    cfg["grid"]["dt"] = 5e-7
    cfg["options"]["use_kspace"] = False
    cfg["sensor"]["record"] = ["p", "p_max", "p_final"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    assert main(["plan", str(path)]) == 0
    assert "HIGH_CFL" in [item["code"] for item in json.loads(capsys.readouterr().out)["warnings"]]
    assert main(["run", str(path), "--out", str(tmp_path / "run")]) == 5
    captured = capsys.readouterr()
    response = json.loads(captured.out)
    failure = json.loads((tmp_path / "run/failure.json").read_text())
    assert response["errors"][0]["code"] == failure["code"] == "NONFINITE_RESULT"
    assert failure["warnings"] == response["warnings"]
    assert "HIGH_CFL" in [item["code"] for item in failure["warnings"]]
    assert "SIMULATION_WARNING" in [item["code"] for item in failure["warnings"]]
    assert {path.name for path in (tmp_path / "run").glob("*.npy")} == {"p.npy", "p_max.npy", "p_final.npy"}
    assert not (tmp_path / "run/manifest.json").exists()
    assert all(json.loads(line)["event"] != "completed" for line in captured.err.splitlines())


def test_raised_solver_error_preserves_validation_and_runtime_warnings(tmp_path, capsys, monkeypatch):
    def fail_solver(*args, **kwargs):
        warnings.warn("runtime diagnostic", RuntimeWarning)
        raise RuntimeError("solver stopped")

    monkeypatch.setattr("kwave.agent.artifacts.kspaceFirstOrder", fail_solver)
    cfg = simulation_config()
    cfg["grid"]["dt"] = 5e-7
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    assert main(["run", str(path), "--out", str(tmp_path / "run")]) == 5
    captured = capsys.readouterr()
    response = json.loads(captured.out)
    failure = json.loads((tmp_path / "run/failure.json").read_text())
    assert failure["warnings"] == response["warnings"]
    assert [item["code"] for item in response["warnings"]] == ["HIGH_CFL", "SIMULATION_WARNING"]
    assert response["warnings"][1]["message"] == "runtime diagnostic"
    for line in captured.err.splitlines():
        assert json.loads(line)["event"] != "completed"


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_missing_runtime_uses_backend_unavailable_exit(tmp_path, capsys):
    binary = tmp_path / "solver"
    binary.write_text("#!/bin/sh\necho 'missing shared library' >&2\nexit 127\n")
    binary.chmod(0o700)
    cfg = simulation_config()
    cfg["options"].update(backend="cpp", binary_path=str(binary))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    assert main(["run", str(path), "--out", str(tmp_path / "run")]) == 4
    response = json.loads(capsys.readouterr().out)
    error = response["errors"][0]
    failure = json.loads((tmp_path / "run/failure.json").read_text())
    assert error["code"] == failure["code"] == "BACKEND_UNAVAILABLE"
    assert error["returncode"] == 127
    assert "missing shared library" in error["message"]


def test_planning_on_filesystem_without_hard_links(tmp_path, monkeypatch):
    def no_links(*args, **kwargs):
        raise OSError(errno.ENOTSUP, "hard links unavailable")

    monkeypatch.setattr(os, "link", no_links)
    cfg = simulation_config()
    first = plan(cfg, array_dir=tmp_path).to_dict()
    assert plan(cfg, array_dir=tmp_path).to_dict() == first
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize("record", ["u", "ux", "uy"])
def test_windows_bundled_velocity_rejected_during_planning(tmp_path, monkeypatch, record):
    monkeypatch.setattr(kwave, "PLATFORM", "windows")
    monkeypatch.setattr(kwave, "BINARY_VERSION", "v1.4.2")
    cfg = simulation_config()
    cfg["options"]["backend"] = "cpp"
    cfg["sensor"]["record"] = [record]
    with pytest.raises(KWaveInputError, match="returns zeros") as error:
        plan(cfg)
    assert error.value.field == "sensor.record"
    assert error.value.code == "UNSUPPORTED_FEATURE"


def test_corrected_custom_windows_binary_allows_velocity(tmp_path, monkeypatch):
    monkeypatch.setattr(kwave, "PLATFORM", "windows")
    monkeypatch.setattr(kwave, "BINARY_VERSION", "v1.4.2")
    binary = tmp_path / "corrected.exe"
    binary.write_bytes(b"")
    binary.chmod(0o700)
    cfg = simulation_config()
    cfg["options"].update(backend="cpp", binary_path=str(binary))
    cfg["sensor"]["record"] = ["u"]
    assert plan(cfg)


@pytest.mark.parametrize("command", ["plan", "run"])
@pytest.mark.parametrize("failure", ["missing_binary", "invalid_sensor"])
def test_planning_failure_preserves_earlier_warnings(tmp_path, capsys, command, failure):
    cfg = simulation_config()
    cfg["grid"]["dt"] = 5e-7
    if failure == "missing_binary":
        cfg["options"].update(backend="cpp", binary_path=str(tmp_path / "missing"))
        code, exit_code, warning = "BACKEND_UNAVAILABLE", 4, "HIGH_CFL"
    else:
        cfg["medium"].update(alpha_coeff=0.1, alpha_power=4)
        cfg["sensor"]["record"] = ["unknown"]
        code, exit_code, warning = "UNSUPPORTED_FEATURE", 2, "ALPHA_POWER_RANGE"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    args = [command, str(path)]
    if command == "run":
        args += ["--out", str(tmp_path / "run")]
    assert main(args) == exit_code
    response = json.loads(capsys.readouterr().out)
    assert response["errors"][0]["code"] == code
    assert warning in [item["code"] for item in response["warnings"]]
