import copy
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from kwave.agent import KWaveInputError, KWaveWarning, inspect_run, plan, run
from kwave.agent.config import ResolvedSimulation, _prepare
from kwave.kspaceFirstOrder import kspaceFirstOrder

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
    normalized, objects, _, _, _ = _prepare(resolved.to_dict()["config"], Path.cwd())
    expected = kspaceFirstOrder(*objects, **normalized["options"], quiet=True)
    events = []
    manifest = run(resolved, tmp_path / "run", progress_callback=events.append)
    for name, data in expected.items():
        actual = np.load(tmp_path / "run" / manifest["outputs"][name]["path"])
        np.testing.assert_array_equal(actual, data)
        assert manifest["outputs"][name]["dtype"] == dtype
    assert [e["step"] for e in events if e["event"] == "progress"] == list(range(1, 7))
    assert events[0]["event"] == "started" and events[-1]["event"] == "completed"
    assert inspect_run(tmp_path / "run") == manifest


@pytest.mark.parametrize("mode", ["additive", "additive-no-correction", "dirichlet"])
@pytest.mark.parametrize("component", ["p", "ux", "uy", "uz"])
def test_time_sources(tmp_path, mode, component):
    cfg = config(3)
    cfg["source"] = {
        component: [0, 1, 0, -1, 0, 0],
        "p_mask" if component == "p" else "u_mask": cfg["sensor"]["mask"],
        "p_mode" if component == "p" else "u_mode": mode,
    }
    doc = plan(cfg).to_dict()
    normalized, objects, _, _, _ = _prepare(doc["config"], Path.cwd())
    expected = kspaceFirstOrder(*objects, **normalized["options"], quiet=True)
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
    assert manifest["outputs"]["ux_final"]["spatial_grid"] == "staggered"
    assert all(v["nonfinite_count"] == 0 for v in manifest["outputs"].values())


def test_cartesian_and_record_start(tmp_path):
    cfg = config()
    cfg["sensor"].update(mask=[[0.0, 1e-4], [0.0, 1e-4]], record_start_index=3)
    manifest = run(cfg, tmp_path / "cart")
    assert manifest["outputs"]["p"]["shape"] == [2, 4]
    assert manifest["outputs"]["p"]["sensor_order"] == "input_coordinates"


def test_plan_purity_freeze_defaults_memory(tmp_path, monkeypatch):
    cfg = config()
    cfg.pop("sensor")
    before = copy.deepcopy(cfg)
    monkeypatch.setattr("kwave.solvers.kspace_solver.Simulation.run", lambda *a, **k: pytest.fail("plan ran solver"))
    result = plan(cfg)
    assert cfg == before
    doc = result.to_dict()
    assert doc["derived"]["expanded_N"] == [16, 16]
    assert doc["derived"]["memory"]["recording_bytes"] == 12 * 12 * 6 * 8
    assert doc["derived"]["memory"]["total_estimate_bytes"] > doc["derived"]["memory"]["recording_bytes"]
    assert doc["config"]["options"]["smooth_p0"] is False
    doc["config"]["options"]["smooth_p0"] = True
    assert result.to_dict()["config"]["options"]["smooth_p0"] is False
    with pytest.raises(AttributeError):
        result._json = ""
    assert plan(result).to_dict() == result.to_dict()
    p = tmp_path / "plan.json"
    p.write_text(result.to_json())
    assert plan(p).to_dict() == result.to_dict()


def test_replay_and_input_integrity(tmp_path):
    cfg = config()
    np.save(tmp_path / "p0.npy", cfg["source"]["p0"])
    cfg["source"]["p0"] = {"path": "p0.npy"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    frozen = plan(path)
    run(frozen, tmp_path / "first")
    np.save(tmp_path / "p0.npy", np.ones((12, 12)))
    with pytest.raises(KWaveInputError, match="changed"):
        run(frozen, tmp_path / "changed")
    assert not (tmp_path / "changed").exists()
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
    doc = plan(cfg).to_dict()
    assert doc["warnings"][0]["code"] == "HIGH_CFL"
    assert doc["warnings"][0]["field"] == "grid.dt"
    assert "cfl" not in doc["config"]["grid"]


@pytest.mark.parametrize("quiet", [True, False])
def test_solver_progress_both_loops(quiet):
    cfg, objects, _, _, _ = _prepare(config(), Path.cwd())
    events = []
    kspaceFirstOrder(*objects, **cfg["options"], quiet=quiet, progress_callback=lambda s, n: events.append((s, n)))
    assert events == [(s, 6) for s in range(1, 7)]


def test_cli_json_and_events(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config()))
    planned = cli("plan", path)
    assert planned.returncode == 0, planned.stderr + planned.stdout
    assert json.loads(planned.stdout)["result"]["config"]["options"]["dtype"] == "float64"
    result = cli("run", path, "--out", tmp_path / "run")
    assert result.returncode == 0, result.stderr + result.stdout
    assert len(result.stdout.splitlines()) == 1
    events = [json.loads(line) for line in result.stderr.splitlines()]
    assert events[0]["event"] == "started"
    assert events[-1]["event"] == "completed"
    checked = cli("inspect", tmp_path / "run")
    assert checked.returncode == 0
    assert json.loads(checked.stdout)["result"]["outputs"]["p"]["shape"] == [2, 6]
    logged = cli("run", path, "--out", tmp_path / "run2", "--events", tmp_path / "events.jsonl")
    assert logged.returncode == 0 and not logged.stderr
    assert json.loads((tmp_path / "events.jsonl").read_text().splitlines()[-1])["event"] == "completed"


@pytest.mark.parametrize(
    "args,code,error",
    [
        ([], 2, "CLI_USAGE"),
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


def test_inspect_corruption_and_traversal(tmp_path):
    run(config(), tmp_path / "run")
    manifest_path = tmp_path / "run/manifest.json"
    original = json.loads(manifest_path.read_text())
    altered = copy.deepcopy(original)
    altered["outputs"]["p"]["path"] = "../../escape.npy"
    manifest_path.write_text(json.dumps(altered))
    with pytest.raises(KWaveInputError, match="inside"):
        inspect_run(tmp_path / "run")
    manifest_path.write_text(json.dumps(original))
    np.save(tmp_path / "run/p.npy", [9])
    with pytest.raises(KWaveInputError, match="changed"):
        inspect_run(tmp_path / "run")


def test_solver_failure_recorded(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("solver failed")

    monkeypatch.setattr("kwave.agent.artifacts.kspaceFirstOrder", broken)
    with pytest.raises(RuntimeError, match="solver failed"):
        run(config(), tmp_path / "run")
    assert not (tmp_path / "run/manifest.json").exists()
    assert json.loads((tmp_path / "run/failure.json").read_text())["status"] == "error"


def test_nonfinite_flag(tmp_path, monkeypatch):
    monkeypatch.setattr("kwave.agent.artifacts.kspaceFirstOrder", lambda *a, **k: {"p": np.full((2, 6), np.nan)})
    manifest = run(config(), tmp_path / "run")
    assert manifest["status"] == "warning"
    assert manifest["outputs"]["p"]["nonfinite_count"] == 12


def test_cpp_real(tmp_path, cpp_available):
    cfg = config(3)
    cfg["options"].update(backend="cpp", num_threads=1)
    manifest = run(cfg, tmp_path / "cpp")
    assert manifest["outputs"]["p"]["shape"] == [6, 2]
    assert manifest["outputs"]["p"]["axes"] == ["time", "sensor"]
    assert manifest["outputs"]["p"]["sensor_order"] == "F"
    assert manifest["derived"]["sensor_order"] == "F"
    assert manifest["versions"]["binary"]
    assert manifest["outputs"]["p"]["nonfinite_count"] == 0


@pytest.mark.parametrize("command", ["plan", "run", "inspect", "docs"])
def test_cli_in_process(tmp_path, capsys, command):
    from kwave.agent.cli import main

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(config()))
    if command == "inspect":
        run(config(), tmp_path / "run")
    args = {
        "plan": ["plan", str(cfg)],
        "run": ["run", str(cfg), "--out", str(tmp_path / "run")],
        "inspect": ["inspect", str(tmp_path / "run")],
        "docs": ["docs"],
    }[command]
    assert main(args) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["status"] == "ok"
    for line in output.err.splitlines():
        json.loads(line)


def test_cli_exception_taxonomy(tmp_path, monkeypatch, capsys):
    from kwave.agent import cli as module

    for error, expected in [
        (OSError("disk"), 3),
        (RuntimeError("solver"), 5),
        (json.JSONDecodeError("bad", "", 0), 2),
        (KeyError("outputs"), 2),
        (KWaveInputError("gpu", code="BACKEND_UNAVAILABLE"), 4),
    ]:

        def boom(*a, **k):
            raise error

        monkeypatch.setattr(module, "plan", boom)
        assert module.main(["plan", "any"]) == expected
        assert json.loads(capsys.readouterr().out)["status"] == "error"
    assert module.main([]) == 2
    json.loads(capsys.readouterr().out)


def test_cli_warning_and_diagnostics(tmp_path, capsys, monkeypatch):
    from kwave.agent import cli as module

    cfg = config()
    cfg["grid"]["dt"] = 1e-7
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    assert module.main(["plan", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "warning"

    def noisy(*a):
        print("library diagnostic")
        return {"warnings": []}

    monkeypatch.setattr(module, "inspect_run", noisy)
    assert module.main(["inspect", "anything"]) == 0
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
    assert plan(cfg).to_dict()["config"]["medium"]["density"]["sha256"]


def test_config_shapes_and_modes():
    variations = [
        (None, None),
        ([], None),
        ({"schema_version": 999}, None),
        ({"config": {}, "schema_version": 999}, None),
    ]
    for cfg, _ in variations:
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
        ({"backend": "cpp"}, {"record": ["u"]}, {}),
        ({"backend": "cpp"}, {"record_start_index": 2}, {}),
        ({"backend": "cpp", "dtype": "float32"}, {}, {}),
        ({"backend": "cpp", "use_kspace": False}, {}, {}),
        ({"backend": "cpp"}, {"mask": [[0], [0]]}, {}),
        ({"pml_inside": True}, {"record": ["p_final"]}, {}),
        ({"pml_alpha": 0}, {"record": ["p_final"]}, {}),
    ]:
        cfg = config()
        cfg["options"].update(options)
        cfg["sensor"].update(sensor)
        cfg["source"].update(source)
        with pytest.raises(KWaveInputError) as exc:
            plan(cfg)
        assert exc.value.code == "UNSUPPORTED_FEATURE"
    cfg = config()
    cfg["options"]["backend"] = "cpp"
    cfg["source"] = {"p": [1, 2], "p_mask": cfg["sensor"]["mask"]}
    with pytest.raises(KWaveInputError, match="scaling"):
        plan(cfg)
    cfg = config(1)
    cfg["sensor"]["record"] = ["p_max"]
    with pytest.raises(KWaveInputError, match="aggregate"):
        plan(cfg)


def test_backend_availability(tmp_path, monkeypatch):
    import types

    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=lambda: 0)))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    cfg = config()
    cfg["options"]["device"] = "gpu"
    with pytest.raises(KWaveInputError) as exc:
        plan(cfg)
    assert exc.value.code == "BACKEND_UNAVAILABLE"
    cfg["options"].update(device="cpu", backend="cpp", binary_path=str(tmp_path / "absent"))
    with pytest.raises(KWaveInputError) as exc:
        plan(cfg)
    assert exc.value.code == "BACKEND_UNAVAILABLE"


def test_mask_defaults_and_numpy_inputs(tmp_path):
    cfg = config()
    cfg["sensor"]["mask"] = True
    cfg["source"]["p0"] = np.array(cfg["source"]["p0"])
    doc = plan(cfg).to_dict()
    assert doc["derived"]["sensor_points"] == 144
    cfg["options"]["pml_size"] = "auto"
    # Auto PML can exceed the tiny test grid, and uses the same validator as run.
    with pytest.raises(KWaveInputError):
        plan(cfg)


def test_manifest_metadata_and_missing_output(tmp_path, monkeypatch):
    manifest = run(config(), tmp_path / "run")
    p = tmp_path / "run/manifest.json"
    original = copy.deepcopy(manifest)
    for key, value in [("shape", [99]), ("dtype", "float32")]:
        manifest = copy.deepcopy(original)
        manifest["outputs"]["p"][key] = value
        p.write_text(json.dumps(manifest))
        with pytest.raises(KWaveInputError, match="metadata"):
            inspect_run(tmp_path / "run")
    manifest["schema_version"] = 99
    p.write_text(json.dumps(manifest))
    with pytest.raises(KWaveInputError, match="version"):
        inspect_run(tmp_path / "run")
    monkeypatch.setattr("kwave.agent.artifacts.kspaceFirstOrder", lambda *a, **k: {})
    with pytest.raises(RuntimeError, match="omitted"):
        run(config(), tmp_path / "missing")


def test_snapshot_changed_during_copy(tmp_path, monkeypatch):
    from kwave.agent.artifacts import _snapshot

    source = tmp_path / "array.npy"
    np.save(source, [1])
    from kwave.agent.config import file_hash

    ref = {"path": str(source), "sha256": file_hash(source)}
    with pytest.raises(KWaveInputError, match="changed"):
        _snapshot(dict(ref, sha256="wrong"), tmp_path, "data")
    monkeypatch.setattr(shutil, "copyfile", lambda src, dst: Path(dst).write_bytes(b"changed"))
    with pytest.raises(KWaveInputError, match="copied"):
        _snapshot(ref, tmp_path, "data")


def test_recipe_script(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples/agent_recipes.py"), "--out", str(tmp_path / "recipes")], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "recipes/pressure.png").stat().st_size > 0
    assert (tmp_path / "recipes/diagnosed-error.json").exists()


def test_non_json_numeric_error(tmp_path, capsys):
    from kwave.agent.cli import main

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
    if single:
        cpp = cpp.reshape(1, -1)
    else:
        c_indices = np.flatnonzero(mask)
        f_indices = np.flatnonzero(mask.ravel(order="F"))
        f_equiv = np.ravel_multi_index(np.unravel_index(c_indices, mask.shape), mask.shape, order="F")
        cpp = cpp.T[np.searchsorted(f_indices, f_equiv)]
    np.testing.assert_allclose(cpp, py, atol=1e-6, rtol=1e-4)
    assert native["outputs"]["p"]["sensor_order"] == "C"
    assert compiled["outputs"]["p"]["sensor_order"] == "F"


def test_cpp_nt_one_and_ambiguous_count(tmp_path, cpp_available):
    cfg = config()
    cfg["options"].update(backend="cpp", num_threads=1)
    cfg["grid"]["Nt"] = 1
    manifest = run(cfg, tmp_path / "cpp")
    assert manifest["outputs"]["p"]["axes"] == ["sensor"]
    assert manifest["derived"]["sensor_order"] == "C"
    cfg["grid"]["Nt"] = 2
    with pytest.raises(KWaveInputError, match="ambiguous"):
        plan(cfg)


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_cpp_unloadable_executable(tmp_path):
    binary = tmp_path / "broken-binary"
    binary.write_text("#!/bin/sh\necho missing-runtime >&2\nexit 127\n")
    binary.chmod(0o755)
    cfg = config()
    cfg["options"].update(backend="cpp", binary_path=str(binary))
    with pytest.raises(KWaveInputError, match="missing-runtime") as exc:
        plan(cfg)
    assert exc.value.code == "BACKEND_UNAVAILABLE"


@pytest.fixture
def cpp_available():
    cfg = config()
    cfg["options"]["backend"] = "cpp"
    try:
        plan(cfg)
    except KWaveInputError as exc:
        if exc.code == "BACKEND_UNAVAILABLE" and os.environ.get("KWPY_REQUIRE_CPP") != "1":
            pytest.skip(str(exc))
        raise


def test_shared_time_error_field_and_cpp_callback():
    from kwave.kgrid import kWaveGrid
    from kwave.solvers.validation import validate_time_stepping

    with pytest.raises(KWaveInputError) as exc:
        validate_time_stepping(kWaveGrid([12], [1e-4]))
    assert exc.value.field == "grid"
    cfg, objects, _, _, _ = _prepare(config(), Path.cwd())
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
