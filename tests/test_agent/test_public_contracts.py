"""Public-contract regressions for planning and execution."""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from kwave.agent import KWaveInputError, plan, run
from kwave.agent.cli import main
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder


def simulation_case(ndim=2, sensors=3, steps=40):
    shape = (16,) * ndim
    pressure = np.zeros(shape)
    pressure[(8,) * ndim] = 1.0
    mask = np.zeros(shape, dtype=bool)
    indices = np.random.default_rng(42).choice(mask.size, sensors, replace=False)
    mask.ravel()[indices] = True
    config = {
        "grid": {"N": list(shape), "spacing": [1e-4] * ndim, "Nt": steps, "dt": 1e-8},
        "medium": {"sound_speed": 1500, "density": 1000},
        "source": {"p0": pressure.tolist()},
        "sensor": {"mask": mask.tolist(), "record": ["p"]},
        "options": {"pml_size": 2, "smooth_p0": False},
    }
    grid = kWaveGrid(list(shape), [1e-4] * ndim)
    grid.setTime(steps, 1e-8)
    medium = kWaveMedium(sound_speed=1500, density=1000)
    source = kSource()
    source.p0 = pressure
    sensor = kSensor(mask=mask)
    return config, (grid, medium, source, sensor)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("sensors,steps", [(3, 40), (40, 40), (1, 40), (3, 1), (1, 1)])
def test_public_solver_and_agent_share_sensor_time_contract(tmp_path, ndim, sensors, steps, cpp_available):
    config, objects = simulation_case(ndim, sensors, steps)
    expected = kspaceFirstOrder(*objects, **config["options"], quiet=True)["p"]
    actual = kspaceFirstOrder(*objects, **config["options"], backend="cpp", num_threads=1, quiet=True)["p"]
    assert expected.shape == actual.shape == (sensors, steps)
    assert actual.flags.c_contiguous
    np.testing.assert_allclose(actual, expected, atol=5e-7, rtol=5e-4)
    if np.linalg.norm(expected):
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-5
    config["options"].update(backend="cpp", num_threads=1)
    manifest = run(config, tmp_path / "run")
    np.testing.assert_allclose(np.load(tmp_path / "run/p.npy"), actual, atol=1e-7, rtol=1e-5)
    assert manifest["outputs"]["p"]["axes"] == ["sensor", "time"]
    assert manifest["outputs"]["p"]["sensor_order"] == "C"


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_singular_absorption_fails_planning(tmp_path, capsys, backend):
    config, objects = simulation_case()
    config["medium"].update(alpha_coeff=0.5, alpha_power=1.0)
    config["options"]["backend"] = backend
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["plan", str(path)]) == 2
    output = capsys.readouterr()
    error = json.loads(output.out)["errors"][0]
    assert error["field"] == "medium.alpha_power"
    assert output.err == ""
    objects[1].alpha_coeff = 0.5
    objects[1].alpha_power = 1.0
    with pytest.raises(KWaveInputError, match="singular"):
        kspaceFirstOrder(*objects, **config["options"], quiet=True)
    assert not (tmp_path / "config.arrays").exists()


def test_no_dispersion_allows_unity_absorption(tmp_path):
    config, _ = simulation_case()
    config["medium"].update(alpha_coeff=0.5, alpha_power=1.0, alpha_mode="no_dispersion")
    assert plan(config)
    manifest = run(config, tmp_path / "run")
    assert manifest["status"] == "ok"
    assert np.isfinite(np.load(tmp_path / "run/p.npy")).all()


def test_cpp_near_unity_warns_during_plan():
    config, _ = simulation_case()
    config["options"]["backend"] = "cpp"
    config["medium"].update(alpha_coeff=0.5, alpha_power=1.01)
    resolved = plan(config)
    assert any("dispersion-singular" in warning["message"] for warning in resolved.warnings)


@pytest.mark.parametrize("field", ["sound_speed", "density"])
def test_invalid_medium_precedes_automatic_time(tmp_path, capsys, field):
    config, _ = simulation_case()
    config["grid"].pop("Nt")
    config["grid"].pop("dt")
    config["grid"]["cfl"] = 0.3
    config["medium"][field] = 0
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["plan", str(path)]) == 2
    output = capsys.readouterr()
    assert json.loads(output.out)["errors"][0]["field"] == "medium." + field
    assert output.err == ""


def test_planning_warnings_remain_structured(tmp_path, capsys):
    config, _ = simulation_case()
    config["medium"].update(alpha_coeff=0.1, alpha_power=4)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["plan", str(path)]) == 0
    output = capsys.readouterr()
    warnings = json.loads(output.out)["warnings"]
    assert [warning["code"] for warning in warnings] == ["ALPHA_POWER_RANGE"]
    assert output.err == ""


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_planning_does_not_execute_and_run_preserves_binary_error(tmp_path, capsys, stream):
    marker = tmp_path / "executed"
    binary = tmp_path / "solver"
    redirect = " >&2" if stream == "stderr" else ""
    binary.write_text(f"#!/bin/sh\ntouch '{marker}'\necho 'Illegal value of alpha_power'{redirect}\nexit 7\n")
    binary.chmod(0o700)
    config, _ = simulation_case()
    config["options"].update(backend="cpp", binary_path=str(binary))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert main(["plan", str(path)]) == 0
    assert not marker.exists()
    capsys.readouterr()
    assert main(["run", str(path), "--out", str(tmp_path / "run")]) == 5
    output = capsys.readouterr()
    error = json.loads(output.out)["errors"][0]
    assert marker.exists()
    assert error["code"] == "BACKEND_FAILED"
    assert "Illegal value of alpha_power" in error["message"]
    assert error["returncode"] == 7
    failure = json.loads((tmp_path / "run/failure.json").read_text())
    assert {key: failure[key] for key in error} == error
    assert not (tmp_path / "run/manifest.json").exists()
    for line in output.err.splitlines():
        assert json.loads(line)["event"] != "completed"


def test_nonfinite_cli_is_failure(tmp_path, capsys, monkeypatch):
    config, _ = simulation_case()
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr("kwave.agent.artifacts.kspaceFirstOrder", lambda *a, **k: {"p": np.full((3, 40), np.inf)})
    assert main(["run", str(path), "--out", str(tmp_path / "run")]) == 5
    output = capsys.readouterr()
    error = json.loads(output.out)["errors"][0]
    assert error["code"] == "NONFINITE_RESULT"
    assert "120 non-finite" in error["message"]
    assert not (tmp_path / "run/manifest.json").exists()
    assert np.isinf(np.load(tmp_path / "run/p.npy")).all()
    assert "completed" not in [json.loads(line)["event"] for line in output.err.splitlines()]


def test_repeated_and_concurrent_plans_reuse_arrays(tmp_path):
    config, _ = simulation_case()
    config.pop("sensor")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with ThreadPoolExecutor(3) as pool:
        docs = list(pool.map(lambda _: plan(path).to_dict(), range(3)))
    assert docs[0] == docs[1] == docs[2] == plan(path).to_dict()
    assert "mask" not in docs[0]["sensor"]
    assert len(list((tmp_path / "config.arrays").iterdir())) == 1
    original = np.load(docs[0]["source"]["p0"]["path"]).copy()
    config["source"]["p0"][1][1] = 2.0
    path.write_text(json.dumps(config))
    changed = plan(path).to_dict()
    assert changed["source"]["p0"]["path"] != docs[0]["source"]["p0"]["path"]
    np.testing.assert_array_equal(np.load(docs[0]["source"]["p0"]["path"]), original)
    assert len(list((tmp_path / "config.arrays").iterdir())) == 2


def test_omitted_mask_replays_without_mask_file(tmp_path):
    config, objects = simulation_case()
    config.pop("sensor")
    objects[-1].mask = np.ones((16, 16), dtype=bool)
    expected = kspaceFirstOrder(*objects, **config["options"], quiet=True)["p"]
    manifest = run(config, tmp_path / "first")
    assert "mask" not in manifest["config"]["sensor"]
    assert len(list((tmp_path / "first/inputs").iterdir())) == 1
    np.testing.assert_array_equal(np.load(tmp_path / "first/p.npy"), expected)
    shutil.move(tmp_path / "first", tmp_path / "moved")
    run(tmp_path / "moved/resolved.json", tmp_path / "replay")
    np.testing.assert_array_equal(np.load(tmp_path / "replay/p.npy"), expected)


def test_modified_content_named_array_is_rejected(tmp_path):
    config, _ = simulation_case()
    document = plan(config, array_dir=tmp_path).to_dict()
    np.save(document["source"]["p0"]["path"], np.zeros((16, 16)))
    with pytest.raises(KWaveInputError, match="modified"):
        plan(config, array_dir=tmp_path)
    assert not list(tmp_path.glob("*.tmp"))


def test_progress_throttling_keeps_first_and_last_step(tmp_path, capsys, monkeypatch):
    config, _ = simulation_case(steps=40)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr("kwave.agent.cli.time.monotonic", lambda: 1.0)
    assert main(["run", str(path), "--out", str(tmp_path / "run")]) == 0
    output = capsys.readouterr()
    events = [json.loads(line) for line in output.err.splitlines()]
    assert [event["step"] for event in events if event["event"] == "progress"] == [1, 40]
    assert events[0]["event"] == "started"
    assert events[-1]["event"] == "completed"


@pytest.mark.parametrize("modified", [False, True])
def test_concurrent_array_publication_preserves_existing_file(tmp_path, monkeypatch, modified):
    def concurrent_rename(source, target):
        if modified:
            np.save(target, np.zeros((16, 16)))
        else:
            shutil.copyfile(source, target)
        raise FileExistsError(target)

    def replacement_denied(source, target):
        raise PermissionError("Windows reader holds the destination open")

    monkeypatch.setattr(os, "rename", concurrent_rename)
    monkeypatch.setattr(os, "replace", replacement_denied)
    config, _ = simulation_case()
    config.pop("sensor")
    if modified:
        with pytest.raises(KWaveInputError, match="modified"):
            plan(config, array_dir=tmp_path)
    else:
        document = plan(config, array_dir=tmp_path).to_dict()
        np.testing.assert_array_equal(np.load(document["source"]["p0"]["path"]), config["source"]["p0"])
    assert len(list(tmp_path.glob("*.npy"))) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_plan_rejects_invalid_json_and_missing_sound_speed(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{")
    with pytest.raises(KWaveInputError, match="Invalid JSON"):
        plan(path)
    config, _ = simulation_case()
    config["medium"].pop("sound_speed")
    with pytest.raises(KWaveInputError, match="Sound speed"):
        plan(config, array_dir=tmp_path)


def test_plan_accepts_cfl_without_t_end(tmp_path):
    config, _ = simulation_case()
    config["grid"].pop("Nt")
    config["grid"].pop("dt")
    config["grid"]["cfl"] = 0.3
    document = plan(config, array_dir=tmp_path).to_dict()
    assert document["grid"]["Nt"] > 1 and document["grid"]["dt"] > 0


def test_plan_wraps_unexpected_library_errors(monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("library rejected the grid")

    monkeypatch.setattr("kwave.agent.config._prepare_simulation", boom)
    config, _ = simulation_case()
    with pytest.raises(KWaveInputError, match="library rejected the grid") as exc:
        plan(config)
    assert exc.value.field == "config"


def test_cli_parser_and_module_entrypoint(monkeypatch):
    import runpy

    from kwave.agent.cli import Parser

    with pytest.raises(KWaveInputError, match="bad flag") as exc:
        Parser().error("bad flag")
    assert exc.value.code == "CLI_USAGE"
    monkeypatch.setattr(sys, "argv", ["kwpy"])
    monkeypatch.delitem(sys.modules, "kwave.agent.cli")
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("kwave.agent.cli", run_name="__main__")
    assert stopped.value.code == 0


def test_cpp_helpers_cover_cartesian_mask_and_save_only_guard():
    from kwave.kspaceFirstOrder import _prepare_cpp_simulation, _save_cpp_inputs, _warn_cpp_options

    _, (grid, medium, source, sensor) = simulation_case()
    sensor.mask = np.array([[0.0], [0.0]])
    with pytest.warns(UserWarning, match="dtype="):
        _warn_cpp_options(np.float32, True)
    with pytest.warns(UserWarning, match="use_kspace=False"):
        _warn_cpp_options(np.float64, False)
    simulation = _prepare_cpp_simulation(grid, medium, source, sensor, pml_size=(2, 2), pml_alpha=(2, 2), use_sg=True)
    assert simulation.sensor.mask.shape == (16, 16)
    with pytest.raises(ValueError, match="data_path"):
        _save_cpp_inputs(simulation, None, (2, 2), True)


def test_python_solver_warns_when_pml_size_is_omitted():
    from types import SimpleNamespace

    from kwave.solvers.kspace_solver import Simulation

    _, objects = simulation_case()
    with pytest.warns(UserWarning, match="without explicit pml_size"):
        Simulation(*objects)
    Simulation(SimpleNamespace(), *objects[1:])


def test_array_digest_gives_up_after_repeated_sharing_violations(tmp_path, monkeypatch):
    from kwave.agent.config import _file_digest

    path = tmp_path / "array.npy"
    np.save(path, np.array([1.0]))

    def locked(*args, **kwargs):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "open", locked)
    monkeypatch.setattr("kwave.agent.config.time.sleep", lambda *_: None)
    with pytest.raises(PermissionError, match="locked"):
        _file_digest(path)


def test_array_digest_retries_windows_sharing_violation(tmp_path, monkeypatch):
    opens = {"n": 0}
    real_open = Path.open

    def flaky_open(self, *args, **kwargs):
        if self.suffix == ".npy" and opens["n"] == 0:
            opens["n"] += 1
            raise PermissionError("Windows sharing violation")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_open)
    config, _ = simulation_case()
    config.pop("sensor")
    document = plan(config, array_dir=tmp_path).to_dict()
    np.testing.assert_array_equal(np.load(document["source"]["p0"]["path"]), config["source"]["p0"])
    assert opens["n"] == 1
