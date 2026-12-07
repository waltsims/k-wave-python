import copy
import json
import os
import shutil
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from kwave.agent import KWaveInputError, plan, run
from kwave.agent import cli as cli_module
from kwave.agent.cli import main
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave.solvers.kspace_solver import Simulation
from kwave.solvers.validation import validate_time_stepping

ROOT = Path(__file__).resolve().parents[2]


def config(ndim=2):
    shape = [12] * ndim
    p0 = np.zeros(shape)
    p0[(6,) * ndim] = 1
    mask = np.zeros(shape, dtype=bool)
    mask[(5,) * ndim] = True
    mask[(7,) * ndim] = True
    return {
        "grid": {"N": shape, "spacing": [1e-4] * ndim, "Nt": 6, "dt": 1e-8},
        "medium": {"sound_speed": 1500},
        "source": {"p0": p0.tolist()},
        "sensor": {"mask": mask.tolist(), "record": ["p"]},
        "options": {"pml_size": 2, "smooth_p0": False},
    }


def library_objects(cfg):
    grid = kWaveGrid(cfg["grid"]["N"], cfg["grid"]["spacing"])
    grid.setTime(cfg["grid"]["Nt"], cfg["grid"]["dt"])
    medium = kWaveMedium(**cfg["medium"])
    source = kSource()
    for name, value in cfg["source"].items():
        setattr(source, name, value if name.endswith("_mode") else np.asarray(value))
    sensor = kSensor(mask=np.asarray(cfg["sensor"]["mask"]), record=cfg["sensor"].get("record", ["p"]))
    sensor.record_start_index = cfg["sensor"].get("record_start_index", 1)
    return grid, medium, source, sensor


def cli(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "kwave.agent.cli", *map(str, args)], cwd=cwd, capture_output=True, text=True)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("pml_inside", [True, False])
def test_real_solver_parity(tmp_path, ndim, dtype, pml_inside):
    cfg = config(ndim)
    cfg["options"].update(dtype=dtype, pml_inside=pml_inside)
    cfg["sensor"]["record"] = ["p", "u", "u_staggered"]
    resolved = plan(cfg)
    objects = library_objects(cfg)
    expected = kspaceFirstOrder(*objects, **cfg["options"], quiet=True)
    events = []
    manifest = run(resolved, tmp_path / "run", progress_callback=events.append)
    for name, data in expected.items():
        actual = np.load(tmp_path / "run" / manifest["outputs"][name]["path"])
        np.testing.assert_array_equal(actual, data)
        assert manifest["outputs"][name]["dtype"] == dtype
    assert [e["step"] for e in events if e["event"] == "progress"] == list(range(1, 7))
    assert events[0]["event"] == "started" and events[-1]["event"] == "completed"
    assert json.loads((tmp_path / "run/manifest.json").read_text()) == manifest


@pytest.mark.parametrize("mode", ["additive", "additive-no-correction", "dirichlet"])
@pytest.mark.parametrize("component", ["p", "ux", "uy", "uz"])
def test_time_sources(tmp_path, mode, component):
    cfg = config(3)
    cfg["source"] = {
        component: [0, 1, 0, -1, 0, 0],
        "p_mask" if component == "p" else "u_mask": cfg["sensor"]["mask"],
        "p_mode" if component == "p" else "u_mode": mode,
    }
    objects = library_objects(cfg)
    expected = kspaceFirstOrder(*objects, **cfg["options"], quiet=True)
    manifest = run(cfg, tmp_path / "run")
    np.testing.assert_array_equal(np.load(tmp_path / "run/p.npy"), expected["p"])
    assert manifest["outputs"]["p"]["nonfinite_count"] == 0


@pytest.mark.parametrize("mode,power", [(None, 1.5), ("no_absorption", 1.5), ("no_dispersion", 1.5), ("stokes", 2)])
@pytest.mark.parametrize("sg,kspace", [(True, True), (False, True), (True, False)])
def test_medium_and_options(tmp_path, mode, power, sg, kspace):
    cfg = config()
    speed = np.full((12, 12), 1500.0)
    speed[6:] = 1550.0
    np.save(tmp_path / "speed.npy", speed)
    cfg["medium"].update(
        sound_speed={"path": "speed.npy"},
        density=np.full((12, 12), 1000.0).tolist(),
        alpha_coeff=0.1,
        alpha_power=power,
        alpha_mode=mode,
        BonA=6,
    )
    cfg["options"].update(use_sg=sg, use_kspace=kspace)
    cfg["sensor"]["record"] = ["p", "p_max", "p_min", "p_rms", "p_final", "u_final", "u_max", "I", "I_avg"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    manifest = run(path, tmp_path / "run")
    assert manifest["outputs"]["p_final"]["shape"] == [12, 12]
    assert manifest["outputs"]["p_max"]["shape"] == [2]
    assert manifest["outputs"]["Ix"]["units"] == "W/m^2"
    assert manifest["outputs"]["ux_final"]["spatial_grid"] == ("staggered" if sg else "pressure")
    assert all(v["nonfinite_count"] == 0 for v in manifest["outputs"].values())


def test_cartesian_and_record_start(tmp_path):
    cfg = config()
    cfg["sensor"].update(mask=[[0.0, 1e-4], [0.0, 1e-4]], record_start_index=3)
    manifest = run(cfg, tmp_path / "cart")
    assert manifest["outputs"]["p"]["shape"] == [2, 4]
    assert manifest["outputs"]["p"]["sensor_order"] == "input_coordinates"


def test_plan_freeze_defaults(tmp_path, monkeypatch):
    cfg = config()
    cfg.pop("sensor")
    before = copy.deepcopy(cfg)
    monkeypatch.setattr("kwave.solvers.kspace_solver.Simulation.run", lambda *a, **k: pytest.fail("plan ran solver"))
    result = plan(cfg)
    assert cfg == before
    doc = result.to_dict()
    assert set(doc) == {"schema_version", "grid", "medium", "source", "sensor", "options"}
    assert doc["options"]["smooth_p0"] is False
    doc["options"]["smooth_p0"] = True
    assert result.to_dict()["options"]["smooth_p0"] is False
    with pytest.raises(AttributeError):
        result._json = ""
    assert plan(result).to_dict() == result.to_dict()
    p = tmp_path / "plan.json"
    p.write_text(result.to_json())
    assert plan(p).to_dict() == result.to_dict()


def test_replay_uses_saved_inputs(tmp_path):
    cfg = config()
    np.save(tmp_path / "p0.npy", cfg["source"]["p0"])
    cfg["source"]["p0"] = {"path": "p0.npy"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    frozen = plan(path)
    run(frozen, tmp_path / "first")
    np.save(tmp_path / "p0.npy", np.ones((12, 12)))
    manifest = run(frozen, tmp_path / "changed")
    ref = manifest["config"]["source"]["p0"]
    np.testing.assert_array_equal(np.load(tmp_path / "changed" / ref["path"]), np.ones((12, 12)))
    shutil.move(tmp_path / "first", tmp_path / "moved")
    run(tmp_path / "moved/resolved.json", tmp_path / "replay")
    np.testing.assert_array_equal(np.load(tmp_path / "moved/p.npy"), np.load(tmp_path / "replay/p.npy"))
    with pytest.raises(FileExistsError):
        run(path, tmp_path / "replay")


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("grid.N", [2, 12], "INVALID_INPUT"),
        ("grid.N", [12.5, 12], "INVALID_INPUT"),
        ("grid.N", [], "INVALID_INPUT"),
        ("grid.spacing", [-1, 1e-4], "INVALID_INPUT"),
        ("grid.spacing", [1e-4], "INVALID_INPUT"),
        ("grid.Nt", 0, "INVALID_INPUT"),
        ("grid.dt", float("nan"), "INVALID_INPUT"),
        ("medium.sound_speed", -1, "INVALID_INPUT"),
        ("medium.density", 0, "INVALID_INPUT"),
        ("medium.alpha_coeff", -0.1, "INVALID_INPUT"),
        ("medium.alpha_mode", "bad", "INVALID_INPUT"),
        ("source.p0", [[1]], "SHAPE_MISMATCH"),
        ("source.p_mask", [[1]], "SHAPE_MISMATCH"),
        ("source.p", [1, 2], "INVALID_INPUT"),
        ("source.ux", [1, 2], "INVALID_INPUT"),
        ("source.p_mode", "bad", "INVALID_INPUT"),
        ("sensor.mask", [[1, 2, 3]], "SHAPE_MISMATCH"),
        ("sensor.mask", [[100], [100]], "INVALID_INPUT"),
        ("sensor.record", ["typo"], "UNSUPPORTED_FEATURE"),
        ("sensor.record", [], "INVALID_INPUT"),
        ("sensor.record", "p", "INVALID_INPUT"),
        ("sensor.record_start_index", 7, "INVALID_INPUT"),
        ("sensor.record_start_index", 1.2, "INVALID_INPUT"),
        ("options.dtype", "int32", "INVALID_INPUT"),
        ("options.backend", "bad", "INVALID_INPUT"),
        ("options.device", "bad", "INVALID_INPUT"),
        ("options.smooth_p0", "false", "INVALID_INPUT"),
        ("options.pml_size", 20, "INVALID_INPUT"),
        ("options.pml_size", -1, "INVALID_INPUT"),
        ("options.pml_size", [1, 2, 3], "INVALID_INPUT"),
        ("options.pml_alpha", -1, "INVALID_INPUT"),
        ("options.num_threads", 0, "INVALID_INPUT"),
        ("options.binary_path", 10, "INVALID_INPUT"),
        ("options.num_threads", 1, "UNSUPPORTED_FEATURE"),
        ("options.nonexistent", True, "UNKNOWN_FIELD"),
    ],
)
def test_invalid_inputs(field, value, code):
    cfg = config()
    section, key = field.split(".")
    cfg[section][key] = value
    with pytest.raises(KWaveInputError) as exc:
        plan(cfg)
    assert isinstance(exc.value, ValueError)
    assert exc.value.code == code
    assert exc.value.field and exc.value.constraint and exc.value.suggestion


def test_warning_and_auto_time():
    cfg = config()
    cfg["grid"].pop("Nt")
    cfg["grid"].pop("dt")
    cfg["grid"].update(cfl=0.47, t_end=1e-6)
    resolved = plan(cfg)
    doc = resolved.to_dict()
    notices = resolved.warnings
    assert notices[0]["code"] == "HIGH_CFL"
    assert notices[0]["field"] == "grid.dt"
    assert "cfl" not in doc["grid"]


@pytest.mark.parametrize("quiet", [True, False])
def test_solver_progress_with_quiet_mode(quiet):
    cfg = config()
    objects = library_objects(cfg)
    events = []
    kspaceFirstOrder(*objects, **cfg["options"], quiet=quiet, progress_callback=lambda s, n: events.append((s, n)))
    assert events == [(s, 6) for s in range(1, 7)]


def test_cli_json_and_events(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config()))
    planned = cli("plan", path)
    assert planned.returncode == 0, planned.stderr + planned.stdout
    assert json.loads(planned.stdout)["result"]["options"]["dtype"] == "float64"
    result = cli("run", path, "--out", tmp_path / "run")
    assert result.returncode == 0, result.stderr + result.stdout
    assert len(result.stdout.splitlines()) == 1
    events = [json.loads(line) for line in result.stderr.splitlines()]
    assert events[0]["event"] == "started"
    assert events[-1]["event"] == "completed"
    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    assert manifest == json.loads(result.stdout)["result"]
    assert manifest["outputs"]["p"]["shape"] == [2, 6]
    logged = cli("run", path, "--out", tmp_path / "run2", "--events", tmp_path / "events.jsonl")
    assert logged.returncode == 0 and not logged.stderr
    assert json.loads((tmp_path / "events.jsonl").read_text().splitlines()[-1])["event"] == "completed"


@pytest.mark.parametrize(
    "args,code,error",
    [
        (["plan"], 2, "CLI_USAGE"),
        (["unknown"], 2, "CLI_USAGE"),
        (["plan", "/missing/config.json"], 3, "IO_ERROR"),
        (["run", "x"], 2, "CLI_USAGE"),
    ],
)
def test_cli_errors(args, code, error):
    result = cli(*args)
    assert result.returncode == code
    assert json.loads(result.stdout)["errors"][0]["code"] == error


def test_cli_bad_input_and_existing_out(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{")
    assert json.loads(cli("plan", path).stdout)["errors"][0]["code"] == "INVALID_JSON"
    cfg = config()
    cfg["source"]["p0"] = {"path": "missing.npy"}
    path.write_text(json.dumps(cfg))
    result = cli("plan", path)
    assert result.returncode == 2
    assert json.loads(result.stdout)["errors"][0]["field"] == "source.p0"
    path.write_text(json.dumps(config()))
    result = cli("run", path, "--out", tmp_path)
    assert result.returncode == 3


def test_concurrent_processes(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config()))
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda i: cli("run", path, "--out", tmp_path / str(i)), range(2)))
    assert all(r.returncode == 0 for r in results)
    np.testing.assert_array_equal(np.load(tmp_path / "0/p.npy"), np.load(tmp_path / "1/p.npy"))


def test_solver_failure_recorded(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("solver failed")

    monkeypatch.setattr("kwave.agent.artifacts.kspaceFirstOrder", broken)
    with pytest.raises(RuntimeError, match="solver failed"):
        run(config(), tmp_path / "run")
    assert not (tmp_path / "run/manifest.json").exists()
    assert json.loads((tmp_path / "run/failure.json").read_text())["status"] == "error"


def test_nonfinite_result_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("kwave.agent.artifacts.kspaceFirstOrder", lambda *a, **k: {"p": np.full((2, 6), np.nan)})
    with pytest.raises(FloatingPointError, match="12 non-finite"):
        run(config(), tmp_path / "run")
    failure = json.loads((tmp_path / "run/failure.json").read_text())
    assert failure["code"] == "NONFINITE_RESULT"
    assert not (tmp_path / "run/manifest.json").exists()
    assert np.isnan(np.load(tmp_path / "run/p.npy")).all()


def test_cpp_real(tmp_path, cpp_available):
    cfg = config(3)
    cfg["options"].update(backend="cpp", num_threads=1)
    manifest = run(cfg, tmp_path / "cpp")
    assert manifest["outputs"]["p"]["shape"] == [2, 6]
    assert manifest["outputs"]["p"]["axes"] == ["sensor", "time"]
    assert manifest["outputs"]["p"]["sensor_order"] == "C"
    assert manifest["versions"]["binary"]
    assert manifest["outputs"]["p"]["nonfinite_count"] == 0


@pytest.mark.parametrize("command", ["plan", "run"])
def test_cli_in_process(tmp_path, capsys, command):

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(config()))
    args = {
        "plan": ["plan", str(cfg)],
        "run": ["run", str(cfg), "--out", str(tmp_path / "run")],
    }[command]
    assert main(args) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["status"] == "ok"
    for line in output.err.splitlines():
        json.loads(line)


def test_cli_exception_taxonomy(tmp_path, monkeypatch, capsys):

    for error, expected in [
        (OSError("disk"), 3),
        (RuntimeError("solver"), 5),
        (KWaveInputError("gpu", code="BACKEND_UNAVAILABLE"), 4),
    ]:

        def boom(*a, **k):
            raise error

        monkeypatch.setattr(cli_module, "plan", boom)
        assert cli_module.main(["plan", "any"]) == expected
        assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_cli_warning_and_diagnostics(tmp_path, capsys, monkeypatch):

    cfg = config()
    cfg["grid"]["dt"] = 1e-7
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    assert cli_module.main(["plan", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "warning"

    resolved = plan(config())

    def noisy(*a, **kwargs):
        print("library diagnostic")
        return resolved

    monkeypatch.setattr(cli_module, "plan", noisy)
    assert cli_module.main(["plan", "anything"]) == 0
    output = capsys.readouterr()
    json.loads(output.out)
    assert json.loads(output.err)["event"] == "diagnostic"


def test_array_errors(tmp_path):
    cfg = config()
    for value in [{"path": 4}, {"path": "missing.npy"}, ["bad"], [], [float("inf")], [[1], [2, 3]]]:
        cfg["source"]["p0"] = value
        with pytest.raises(KWaveInputError):
            plan(cfg)
    for name, data in [("object.npy", np.array([object()])), ("nan.npy", np.array([np.nan]))]:
        np.save(tmp_path / name, data)
        cfg["source"]["p0"] = {"path": str(tmp_path / name)}
        with pytest.raises(KWaveInputError):
            plan(cfg)
    np.savez(tmp_path / "archive.npz", a=[1])
    cfg["source"]["p0"] = {"path": str(tmp_path / "archive.npz")}
    with pytest.raises(KWaveInputError):
        plan(cfg)
    np.save(tmp_path / "scalar.npy", np.array(2.0))
    cfg = config()
    cfg["medium"]["density"] = {"path": str(tmp_path / "scalar.npy")}
    assert np.load(plan(cfg).to_dict()["medium"]["density"]["path"]).shape == ()


def test_config_shapes_and_modes():
    for cfg in (None, [], {"schema_version": 999}):
        with pytest.raises(KWaveInputError):
            plan(cfg)
    modifications = [
        ("grid", "N", True),
        ("grid", "dt", True),
        ("grid", "cfl", 0.3),
        ("medium", "sound_speed", [[1, 2]]),
        ("medium", "alpha_power", [1, 2]),
        ("medium", "alpha_coeff", 0.1),
        ("source", "uy", [1]),
        ("source", "p_mask", [2] * 12),
        ("sensor", "mask", [0] * 12),
        ("options", "pml_size", None),
        ("options", "pml_alpha", "bad"),
    ]
    for section, name, value in modifications:
        cfg = config(1)
        cfg[section][name] = value
        with pytest.raises(KWaveInputError):
            plan(cfg)
    cfg = config()
    cfg["source"] = {"p": [[1, 2], [1, 2], [1, 2]], "p_mask": cfg["sensor"]["mask"]}
    with pytest.raises(KWaveInputError, match="Signal shape"):
        plan(cfg)
    cfg = config()
    cfg["sensor"]["mask"] = np.full((12, 12), 0.5).tolist()
    with pytest.raises(KWaveInputError):
        plan(cfg)


def test_unsupported_combinations():
    for options, sensor, source in [
        ({"backend": "cpp"}, {"record": ["u_max"]}, {}),
        ({"backend": "cpp", "dtype": "float32"}, {}, {}),
        ({"backend": "cpp", "use_kspace": False}, {}, {}),
        ({"backend": "cpp"}, {"mask": [[0], [0]]}, {}),
    ]:
        cfg = config()
        cfg["options"].update(options)
        cfg["sensor"].update(sensor)
        cfg["source"].update(source)
        with pytest.raises(KWaveInputError) as exc:
            plan(cfg)
        assert exc.value.code == "UNSUPPORTED_FEATURE"


@pytest.mark.parametrize("device_count", [None, 0, 1])
def test_gpu_availability(monkeypatch, device_count):
    fake = None
    if device_count is not None:
        fake = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=lambda: device_count)))
    monkeypatch.setattr("kwave.agent.backends.cp", fake)
    cfg = config()
    cfg["options"]["device"] = "gpu"
    if device_count:
        assert plan(cfg).to_dict()["options"]["device"] == "gpu"
    else:
        with pytest.raises(KWaveInputError) as exc:
            plan(cfg)
        assert exc.value.code == "BACKEND_UNAVAILABLE"
        assert exc.value.field == "options.device"


def test_gpu_driver_error(monkeypatch):
    def unavailable():
        raise RuntimeError("CUDA driver unavailable")

    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=unavailable)))
    monkeypatch.setattr("kwave.agent.backends.cp", fake)
    cfg = config()
    cfg["options"]["device"] = "gpu"
    with pytest.raises(KWaveInputError, match="CUDA driver unavailable") as exc:
        plan(cfg)
    assert exc.value.code == "BACKEND_UNAVAILABLE"


def test_missing_cpp_executable(tmp_path):
    cfg = config()
    cfg["options"].update(backend="cpp", binary_path=str(tmp_path / "absent"))
    with pytest.raises(KWaveInputError) as exc:
        plan(cfg)
    assert exc.value.code == "BACKEND_UNAVAILABLE"


def test_mask_defaults_and_numpy_inputs(tmp_path):
    cfg = config()
    cfg["sensor"]["mask"] = True
    cfg["source"]["p0"] = np.array(cfg["source"]["p0"])
    doc = plan(cfg).to_dict()
    assert np.count_nonzero(np.load(doc["sensor"]["mask"]["path"])) == 144
    cfg["options"]["pml_size"] = "auto"
    # Auto PML can exceed the tiny test grid, and uses the same validator as run.
    with pytest.raises(KWaveInputError):
        plan(cfg)


def test_solver_missing_output(tmp_path, monkeypatch):
    monkeypatch.setattr("kwave.agent.artifacts.kspaceFirstOrder", lambda *a, **k: {})
    with pytest.raises(RuntimeError, match="omitted"):
        run(config(), tmp_path / "missing")


def test_snapshot_invalid_copy_rejected_before_execution(tmp_path, monkeypatch):
    def broken_copy(src, dst):
        Path(dst).write_bytes(b"broken")

    monkeypatch.setattr(shutil, "copyfile", broken_copy)
    with pytest.raises(KWaveInputError, match="Cannot load"):
        run(config(), tmp_path / "run")
    assert (tmp_path / "run/failure.json").is_file()


def test_recipe_script(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples/agent_recipes.py"), "--out", str(tmp_path / "recipes")], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "recipes/pressure.png").stat().st_size > 0
    assert (tmp_path / "recipes/diagnosed-error.json").exists()


def test_non_json_numeric_error(tmp_path, capsys):

    cfg = config()
    cfg["grid"]["dt"] = float("nan")
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(cfg))
    assert main(["plan", str(path)]) == 2
    error = json.loads(capsys.readouterr().out)["errors"][0]
    assert error["value"] == "nan"


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("single", [True, False])
def test_cpp_sensor_order_and_python_parity(tmp_path, ndim, single, cpp_available):
    cfg = config(ndim)
    mask = np.zeros([12] * ndim, dtype=bool)
    mask[(4, 7) + (5,) * (ndim - 2)] = True
    if not single:
        mask[(7, 4) + (5,) * (ndim - 2)] = True
    cfg["sensor"]["mask"] = mask.tolist()
    native = run(cfg, tmp_path / "python")
    cfg["options"].update(backend="cpp", num_threads=1)
    compiled = run(cfg, tmp_path / "cpp")
    py = np.load(tmp_path / "python/p.npy")
    cpp = np.load(tmp_path / "cpp/p.npy")
    np.testing.assert_allclose(cpp, py, atol=1e-6, rtol=1e-4)
    assert native["outputs"]["p"]["sensor_order"] == "C"
    assert compiled["outputs"]["p"]["sensor_order"] == "C"


def test_cpp_single_time_and_equal_counts(tmp_path, cpp_available):
    cfg = config()
    cfg["options"].update(backend="cpp", num_threads=1)
    cfg["grid"]["Nt"] = 1
    manifest = run(cfg, tmp_path / "cpp")
    assert manifest["outputs"]["p"]["axes"] == ["sensor", "time"]
    assert manifest["outputs"]["p"]["shape"] == [2, 1]
    assert manifest["outputs"]["p"]["sensor_order"] == "C"
    cfg["grid"]["Nt"] = 2
    assert run(cfg, tmp_path / "equal")["outputs"]["p"]["shape"] == [2, 2]


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_cpp_unloadable_executable(tmp_path):
    binary = tmp_path / "broken-binary"
    binary.write_text("#!/bin/sh\necho missing-runtime >&2\nexit 127\n")
    binary.chmod(0o755)
    cfg = config()
    cfg["options"].update(backend="cpp", binary_path=str(binary))
    assert plan(cfg)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run(cfg, tmp_path / "failed")
    assert "missing-runtime" in exc.value.stderr
    failure = json.loads((tmp_path / "failed/failure.json").read_text())
    assert failure["code"] == "BACKEND_UNAVAILABLE"
    assert "missing-runtime" in failure["message"]


def test_shared_time_error_field_and_cpp_callback():

    with pytest.raises(KWaveInputError) as exc:
        validate_time_stepping(kWaveGrid([12], [1e-4]))
    assert exc.value.field == "grid"
    cfg = config()
    objects = library_objects(cfg)
    cfg["options"]["backend"] = "cpp"
    with pytest.raises(ValueError, match="progress_callback"):
        kspaceFirstOrder(*objects, **cfg["options"], progress_callback=lambda *args: None)


def test_recipe_without_arguments(tmp_path):
    environment = dict(os.environ, TMPDIR=str(tmp_path))
    result = subprocess.run([sys.executable, str(ROOT / "examples/agent_recipes.py")], env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    output = Path(result.stdout.strip().removeprefix("Results: "))
    assert output.is_relative_to(tmp_path)
    assert (output / "pressure.png").is_file()


@pytest.mark.parametrize("dtype", ["float32", "float64", ">f4"])
def test_plan_externalizes_payloads_preserving_dtype(tmp_path, dtype):
    cfg = config()
    cfg["source"]["p0"] = np.asarray(cfg["source"]["p0"], dtype=dtype)
    cfg["medium"]["sound_speed"] = np.full((12, 12), 1500, dtype=dtype)
    doc = plan(cfg).to_dict()
    for field, name in [("source", "p0"), ("sensor", "mask"), ("medium", "sound_speed")]:
        ref = doc[field][name]
        assert set(ref) == {"path"}
        assert Path(ref["path"]).parent == tmp_path / "kwpy-arrays"
        expected = np.asarray(cfg[field][name])
        actual = np.load(ref["path"], allow_pickle=False)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
    assert doc["grid"]["N"] == [12, 12]
    assert doc["options"]["pml_size"] == [2, 2]
    assert doc["medium"]["density"] == 1000


def test_all_signal_and_medium_arrays_externalized(tmp_path):
    cfg = config()
    cfg["source"] = {
        "p_mask": cfg["sensor"]["mask"],
        "u_mask": cfg["sensor"]["mask"],
        "p": [[0, 1, 0, -1, 0, 0]],
        "ux": [0, 1, 0],
        "uy": [0, -1, 0],
    }
    for name, value in [("density", 1000), ("alpha_coeff", 0.1), ("BonA", 6)]:
        cfg["medium"][name] = np.full((12, 12), value)
    cfg["medium"]["alpha_power"] = 1.5
    doc = plan(cfg, array_dir=tmp_path / "arrays").to_dict()
    for name in cfg["source"]:
        np.testing.assert_array_equal(np.load(doc["source"][name]["path"]), cfg["source"][name])
    for name in ("density", "alpha_coeff", "BonA"):
        assert np.load(doc["medium"][name]["path"]).shape == (12, 12)
    assert doc["medium"]["alpha_power"] == 1.5
    for ref in (doc["source"]["p_mask"], doc["source"]["u_mask"]):
        np.testing.assert_array_equal(np.load(ref["path"]), np.load(doc["sensor"]["mask"]["path"]))


@pytest.mark.parametrize("override", [False, True])
def test_cli_array_directory_and_compact_json(tmp_path, override):
    cfg = config()
    cfg["grid"]["N"] = [128, 128]
    cfg["source"]["p0"] = np.zeros((128, 128)).tolist()
    cfg["sensor"]["mask"] = np.ones((128, 128), dtype=bool).tolist()
    path = tmp_path / "large.json"
    path.write_text(json.dumps(cfg))
    directory = tmp_path / ("custom" if override else "large.arrays")
    args = ["--array-dir", str(directory)] if override else []
    result = cli("plan", path, *args)
    assert result.returncode == 0, result.stdout
    assert len(result.stdout) < 5000
    doc = json.loads(result.stdout)["result"]
    assert Path(doc["sensor"]["mask"]["path"]).parent == directory
    assert len(list(directory.glob("*.npy"))) == 2
    saved = tmp_path / "resolved.json"
    saved.write_text(json.dumps(doc))
    assert plan(saved).to_dict() == doc


def test_parallel_plans_keep_independent_inputs(tmp_path):
    configs = [config() for _ in range(4)]
    for index, cfg in enumerate(configs):
        cfg["source"]["p0"] = np.full((12, 12), index, dtype=float)
    directory = tmp_path / "arrays"
    with ThreadPoolExecutor(4) as pool:
        plans = list(pool.map(lambda cfg: plan(cfg, array_dir=directory).to_dict(), configs))
    paths = [doc["source"]["p0"]["path"] for doc in plans]
    assert len(set(paths)) == len(configs)
    for cfg, path in zip(configs, paths):
        np.testing.assert_array_equal(np.load(path), cfg["source"]["p0"])


def test_array_reference_rejects_unknown_fields(tmp_path):
    cfg = plan(config()).to_dict()
    cfg["source"]["p0"]["unexpected"] = True
    with pytest.raises(KWaveInputError) as exc:
        plan(cfg)
    assert exc.value.code == "UNKNOWN_FIELD" and exc.value.field == "source.p0"


def test_invalid_input_does_not_write_arrays(tmp_path):
    cfg = config()
    cfg["sensor"]["mask"] = [[1, 0]]
    with pytest.raises(KWaveInputError):
        plan(cfg)
    assert not (tmp_path / "kwpy-arrays").exists()


def test_array_write_failure_cleans_temporary_file(tmp_path, monkeypatch):

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "save", broken)
    with pytest.raises(OSError, match="disk full"):
        plan(config(), array_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_inline_run_snapshot_is_portable_without_extra_store(tmp_path):
    original = tmp_path / "original"
    manifest = run(config(), original)
    assert not (tmp_path / "kwpy-arrays").exists()
    for ref in [manifest["config"]["source"]["p0"], manifest["config"]["sensor"]["mask"]]:
        assert not Path(ref["path"]).is_absolute()
        data = np.load(original / ref["path"], allow_pickle=False)
        assert set(ref) == {"path"} and data.shape == (12, 12)
    moved = tmp_path / "moved"
    shutil.move(original, moved)
    run(moved / "resolved.json", tmp_path / "replay")
    np.testing.assert_array_equal(np.load(moved / "p.npy"), np.load(tmp_path / "replay/p.npy"))
    assert not (moved / "resolved.arrays").exists()


@pytest.mark.parametrize("coordinate", [0.0, 1e-4])
def test_single_1d_cartesian_sensor_stays_one_point(tmp_path, coordinate):
    cfg = config(1)
    cfg["sensor"]["mask"] = [[coordinate]]
    doc = plan(cfg).to_dict()
    assert np.load(doc["sensor"]["mask"]["path"]).shape == (1, 1)
    objects = library_objects(cfg)
    expected = kspaceFirstOrder(*objects, **cfg["options"], quiet=True)
    manifest = run(cfg, tmp_path / "run")
    assert manifest["outputs"]["p"]["shape"] == [1, 6]
    assert manifest["outputs"]["p"]["sensor_order"] == "input_coordinates"
    np.testing.assert_array_equal(np.load(tmp_path / "run/p.npy"), expected["p"])


def test_scalar_mask_file_keeps_reference_and_snapshot(tmp_path):
    cfg = config()
    path = tmp_path / "mask.npy"
    np.save(path, True, allow_pickle=False)
    cfg["sensor"]["mask"] = {"path": str(path)}
    resolved = plan(cfg)
    ref = resolved.to_dict()["sensor"]["mask"]
    assert ref == {"path": str(path)}
    manifest = run(resolved, tmp_path / "run")
    snapshot = manifest["config"]["sensor"]["mask"]
    assert set(snapshot) == {"path"}
    assert np.load(tmp_path / "run" / snapshot["path"]).item() is True
    path.unlink()
    with pytest.raises(KWaveInputError) as exc:
        run(resolved, tmp_path / "missing")
    assert exc.value.code == "MISSING_ARRAY"
    run(tmp_path / "run/resolved.json", tmp_path / "replay")


def test_scalar_sensor_mask_must_be_binary():
    cfg = config()
    cfg["sensor"]["mask"] = 0.5
    with pytest.raises(KWaveInputError, match="boolean or 0/1"):
        plan(cfg)


def assert_minimal_config_values(value):
    assert value is not None
    if isinstance(value, dict):
        if "path" in value:
            assert set(value) == {"path"}
        for item in value.values():
            assert_minimal_config_values(item)
    elif isinstance(value, list):
        for item in value:
            assert_minimal_config_values(item)


def test_saved_configs_are_minimal_and_warnings_are_separate(tmp_path):
    cfg = config()
    cfg["grid"]["dt"] = 1e-7
    cfg["medium"].update(alpha_coeff=None, alpha_power=None, alpha_mode=None, BonA=None)
    cfg["source"].update(p=None, ux=None, uy=None, uz=None, p_mask=None, u_mask=None)
    cfg["options"].update(binary_path=None, device_num=None, num_threads=None)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    resolved = plan(path)
    notices = resolved.warnings
    assert notices[0]["code"] == "HIGH_CFL"
    notices.clear()
    assert resolved.warnings
    doc = resolved.to_dict()
    assert set(doc["source"]) == {"p0"}
    saved = tmp_path / "plan.json"
    saved.write_text(resolved.to_json())
    assert plan(saved).to_dict() == doc
    response = json.loads(cli("plan", path).stdout)
    assert response["status"] == "warning" and response["warnings"]
    manifest = run(saved, tmp_path / "run")
    assert manifest["warnings"]

    for config_doc in (
        doc,
        json.loads(saved.read_text()),
        response["result"],
        manifest["config"],
        json.loads((tmp_path / "run/resolved.json").read_text()),
    ):
        assert set(config_doc) == {"schema_version", "grid", "medium", "source", "sensor", "options"}
        assert_minimal_config_values(config_doc)
    shutil.move(tmp_path / "run", tmp_path / "moved")
    run(tmp_path / "moved/resolved.json", tmp_path / "replay")
    np.testing.assert_array_equal(np.load(tmp_path / "moved/p.npy"), np.load(tmp_path / "replay/p.npy"))


def test_minimal_config_preserves_false_zero_and_source_modes():
    cfg = config()
    cfg["options"].update(use_sg=False, use_kspace=False, pml_alpha=0)
    cfg["medium"].update(alpha_coeff=0, alpha_power=1.5, BonA=0)
    cfg["source"] = {"p": [0, 1, 0], "p_mask": cfg["sensor"]["mask"], "p_mode": "dirichlet"}
    doc = plan(cfg).to_dict()
    assert doc["options"]["use_sg"] is False and doc["options"]["use_kspace"] is False
    assert doc["options"]["pml_alpha"] == [0, 0]
    assert doc["medium"]["alpha_coeff"] == 0 and doc["medium"]["BonA"] == 0
    assert doc["source"]["p_mode"] == "dirichlet" and "u_mode" not in doc["source"]
    cfg["source"] = {"ux": [0, 1, 0], "u_mask": cfg["sensor"]["mask"], "u_mode": "dirichlet"}
    doc = plan(cfg).to_dict()
    assert doc["source"]["u_mode"] == "dirichlet" and "p_mode" not in doc["source"]


def test_path_only_reference_validates_actual_file_shape(tmp_path):
    cfg = plan(config()).to_dict()
    np.save(cfg["source"]["p0"]["path"], np.ones((3, 3)))
    with pytest.raises(KWaveInputError) as exc:
        run(cfg, tmp_path / "invalid")
    assert exc.value.code == "SHAPE_MISMATCH" and exc.value.field == "source.p0"
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("args", [[], ["--help"], ["-h"]])
def test_cli_plain_text_manual(args):
    result = cli(*args)
    assert result.returncode == 0 and result.stderr == ""
    assert result.stdout.startswith("usage: kwpy")
    for section in ("SYNOPSIS", "CONFIGURATION EXAMPLE", "CONFIGURATION FIELDS", "ARRAY FILES", "JSON RESPONSES", "EXIT STATUS"):
        assert section in result.stdout
    assert "{plan,run}" in result.stdout
    assert "jq '.result'" in result.stdout


@pytest.mark.parametrize("command,option", [("plan", "--array-dir"), ("run", "--out")])
def test_cli_subcommand_help(command, option):
    result = cli(command, "--help")
    assert result.returncode == 0 and result.stderr == ""
    assert result.stdout.startswith("usage: kwpy " + command)
    assert option in result.stdout


def test_no_arguments_show_same_help_and_return_success(capsys):

    assert main([]) == 0
    no_args = capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    explicit = capsys.readouterr()
    assert exc.value.code == 0
    assert no_args.out == explicit.out and no_args.err == explicit.err == ""


def test_help_json_example_runs(tmp_path):
    help_text = cli("--help").stdout
    example = help_text.split("CONFIGURATION EXAMPLE", 1)[1].split("CONFIGURATION FIELDS", 1)[0]
    cfg = json.loads(example)
    shape = cfg["grid"]["N"]
    p0 = np.zeros(shape)
    p0[tuple(n // 2 for n in shape)] = 1
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(n // 2 - 1 for n in shape)] = True
    np.save(tmp_path / cfg["source"]["p0"]["path"], p0)
    np.save(tmp_path / cfg["sensor"]["mask"]["path"], mask)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    planned = cli("plan", path)
    assert planned.returncode == 0, planned.stdout
    resolved = tmp_path / "resolved.json"
    resolved.write_text(json.dumps(json.loads(planned.stdout)["result"]))
    executed = cli("run", resolved, "--out", tmp_path / "run")
    assert executed.returncode == 0, executed.stdout
    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    assert manifest["outputs"]["p"]["shape"] == [1, cfg["grid"]["Nt"]]


@pytest.mark.parametrize("quiet", [True, False])
def test_progress_resumes_from_current_step(quiet):

    cfg = config()
    objects = library_objects(cfg)
    simulation = Simulation(*objects, quiet=quiet, pml_size=[cfg["options"]["pml_size"]] * len(cfg["grid"]["N"]))
    simulation.step()
    events = []
    simulation.run(progress_callback=lambda step, total: events.append((step, total)))
    assert events == [(step, 6) for step in range(2, 7)]
