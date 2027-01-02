"""Execute simulations and write portable run artifacts."""

import json
import platform
import shutil
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

import kwave
from kwave.agent.backends import binary_path
from kwave.agent.config import SCHEMA_VERSION, _prepare_simulation, plan
from kwave.errors import error_record, warning_record
from kwave.kspaceFirstOrder import kspaceFirstOrder


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _snapshot_inputs(value, root, field="input"):
    if isinstance(value, dict):
        if set(value) == {"path"}:
            target = root / "inputs" / (field.replace(".", "_") + ".npy")
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(value["path"], target)
            return {"path": target.relative_to(root).as_posix()}
        return {key: _snapshot_inputs(item, root, field + "." + key) for key, item in value.items()}
    return value


def _output_axes(name, config, cartesian):
    if name.endswith("_final"):
        return list("xyz"[: len(config["grid"]["N"])]), None
    aggregate = name.endswith(("_max", "_min", "_rms", "_avg"))
    axes = ["sensor"] if aggregate else ["sensor", "time"]
    return axes, "input_coordinates" if cartesian else "C"


def _output_metadata(name, data, config, cartesian):
    axes, order = _output_axes(name, config, cartesian)
    metadata = {
        "path": name + ".npy",
        "shape": list(data.shape),
        "dtype": data.dtype.name,
        "units": "Pa" if name.startswith("p") else ("W/m^2" if name.startswith("I") else "m/s"),
        "axes": axes,
        "sensor_order": order,
        "nonfinite_count": int(data.size - np.count_nonzero(np.isfinite(data))),
    }
    if name.startswith("u"):
        staggered = config["options"]["use_sg"] and name.endswith(("_final", "_staggered")) and not name.endswith("_non_staggered")
        metadata["spatial_grid"] = "staggered" if staggered else "pressure"
        metadata["time_note"] = (
            "Final velocity and pressure snapshots retain the solver's half-step time offset."
            if name.endswith("_final")
            else "Velocity samples retain the solver's half-step time offset relative to pressure."
        )
    return metadata


def _save_outputs(outputs, config, root, cartesian):
    metadata = {}
    missing = []
    for name in config["sensor"]["record"]:
        if name not in outputs:
            missing.append(name)
            continue
        data = np.asarray(outputs[name])
        np.save(root / (name + ".npy"), data, allow_pickle=False)
        metadata[name] = _output_metadata(name, data, config, cartesian)
    if missing:
        raise RuntimeError(f"Solver omitted requested outputs: {', '.join(missing)}")
    nonfinite = [f"{name}: {info['nonfinite_count']} non-finite values" for name, info in metadata.items() if info["nonfinite_count"]]
    if nonfinite:
        raise FloatingPointError(f"{'; '.join(nonfinite)}; all available requested arrays are saved for diagnosis.")
    return metadata


def _execute_solver(config, objects, emit):
    options = config["options"]
    emit(
        {
            "event": "started",
            "backend": options["backend"],
            "progress": "timesteps" if options["backend"] == "python" else "lifecycle",
        }
    )
    kwargs = dict(options, quiet=True)
    if options["backend"] == "python":
        kwargs["progress_callback"] = lambda step, total: emit({"event": "progress", "step": step, "total": total})
    return kspaceFirstOrder(*objects, **kwargs)


def _collect_warnings(validation_warnings, captured):
    notices = list(validation_warnings)
    seen = {notice["message"] for notice in notices}
    for item in captured:
        warning = warning_record(item.message)
        if warning["message"] not in seen:
            notices.append(warning)
            seen.add(warning["message"])
    return notices


def _runtime_versions(options):
    binary = binary_path(options)
    return {
        "kwave": kwave.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "binary": kwave.BINARY_VERSION if binary and options.get("binary_path") is None else None,
        "binary_path": str(binary) if binary else None,
    }


def _build_manifest(config, metadata, notices, elapsed_seconds):
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "warning" if notices else "ok",
        "config": config,
        "outputs": metadata,
        "warnings": notices,
        "elapsed_seconds": elapsed_seconds,
        "versions": _runtime_versions(config["options"]),
    }


def _execute_saved_run(document, root, began, emit, captured):
    portable = _snapshot_inputs(document, root)
    _write_json(root / "resolved.json", portable)
    config, objects, validation_warnings, cartesian = _prepare_simulation(portable, root)
    outputs = _execute_solver(config, objects, emit)
    metadata = _save_outputs(outputs, config, root, cartesian)
    notices = _collect_warnings(validation_warnings, captured)
    manifest = _build_manifest(portable, metadata, notices, time.monotonic() - began)
    _write_json(root / "manifest.json", manifest)
    emit({"event": "completed", "manifest": str(root / "manifest.json")})
    return manifest


def run(config, out: str | Path, *, progress_callback=None) -> dict:
    """Run a config into a new directory and return its manifest.

    progress_callback receives started/progress/completed event dictionaries.
    """
    with tempfile.TemporaryDirectory(prefix="kwpy-plan-") as array_dir:
        resolved = plan(config, array_dir=array_dir)
        root = Path(out).resolve()
        root.mkdir(parents=True, exist_ok=False)
        began = time.monotonic()
        emit = progress_callback or (lambda event: None)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                return _execute_saved_run(resolved.to_dict(), root, began, emit, captured)
            except Exception as exc:
                exc.kwave_warnings = _collect_warnings(resolved.warnings, captured)
                _write_json(root / "failure.json", {"status": "error", **error_record(exc), "warnings": exc.kwave_warnings})
                raise
