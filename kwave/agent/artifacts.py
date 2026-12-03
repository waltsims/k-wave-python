"""Execution and portable, integrity-checked result manifests."""

import json
import os
import platform
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np

import kwave
from kwave.agent.config import KWaveInputError, _prepare, fail, file_hash, plan
from kwave.kspaceFirstOrder import kspaceFirstOrder


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _snapshot(value, root, field="input"):
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            source = Path(value["path"])
            if file_hash(source) != value["sha256"]:
                fail(field, "Input changed after validation.", "INPUT_CHANGED")
            target = root / "inputs" / (field.replace(".", "_") + ".npy")
            target.parent.mkdir(exist_ok=True)
            # Copy numeric data, never pickle, and verify the copied content.
            import shutil

            shutil.copyfile(source, target)
            if file_hash(target) != value["sha256"]:
                fail(field, "Input changed while being copied.", "INPUT_CHANGED")
            return {"path": target.relative_to(root).as_posix(), "sha256": file_hash(target)}
        return {k: _snapshot(v, root, field + "." + k) for k, v in value.items()}
    return value


def _availability(options):
    if options["device"] == "gpu" and options["backend"] == "python":
        try:
            import cupy

            if cupy.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("No CUDA devices found")
        except Exception as exc:
            fail("options.device", f"GPU unavailable: {exc}", "BACKEND_UNAVAILABLE")
    binary = None
    if options["backend"] == "cpp":
        suffix = ".exe" if kwave.PLATFORM == "windows" else ""
        binary = Path(
            options["binary_path"] or kwave.BINARY_PATH / ("kspaceFirstOrder-" + ("CUDA" if options["device"] == "gpu" else "OMP") + suffix)
        )
        if not binary.is_file() or not os.access(binary, os.X_OK):
            fail("options.binary_path", f"Executable unavailable: {binary}", "BACKEND_UNAVAILABLE")
        try:
            from kwave.solvers.cpp_simulation import CppSimulation  # noqa: F401

            checked = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=10)
            if checked.returncode:
                fail("options.binary_path", checked.stderr or checked.stdout, "BACKEND_UNAVAILABLE")
        except (OSError, ImportError, subprocess.TimeoutExpired) as exc:
            fail("options.binary_path", str(exc), "BACKEND_UNAVAILABLE")
    return binary


def run(config, out, *, progress_callback=None):
    """Run a validated config into a NEW directory and return its manifest.

    Does not overwrite an existing directory. Referenced inputs are copied into
    the run directory; resolved.json can be replayed after moving that directory.
    progress_callback receives event dictionaries (started/progress/completed).
    C++ emits lifecycle events only; it does not advertise timestep progress.
    """
    resolved = plan(config)
    document = resolved.to_dict()
    options = document["config"]["options"]
    binary = _availability(options)
    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    emit = progress_callback or (lambda event: None)
    try:
        portable = _snapshot(document, root)
        _write_json(root / "resolved.json", portable)
        # Prepare from the saved inputs: the execution uses the same snapshot it records.
        cfg, objects, notices, _, _ = _prepare(portable["config"], root)
        event = {
            "event": "started",
            "backend": options["backend"],
            "progress": "timesteps" if options["backend"] == "python" else "lifecycle",
        }
        emit(event)
        kwargs = dict(cfg["options"])
        kwargs.update(quiet=True)
        if options["backend"] == "python":
            kwargs["progress_callback"] = lambda step, total: emit({"event": "progress", "step": step, "total": total})
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            outputs = kspaceFirstOrder(*objects, **kwargs)
        notices.extend(
            {"code": "SIMULATION_WARNING", "message": str(w.message)}
            for w in captured
            if str(w.message) not in {v["message"] for v in notices}
        )
        info = {}
        requested = set(cfg["sensor"]["record"])
        for name in sorted(requested):
            if name not in outputs:
                raise RuntimeError(f"Solver omitted requested output: {name}")
            data = np.asarray(outputs[name])
            target = root / (name + ".npy")
            np.save(target, data, allow_pickle=False)
            final = name.endswith("_final")
            aggregate = name.endswith(("_max", "_min", "_rms", "_avg"))
            order = document["derived"]["sensor_order"]
            if options["backend"] == "cpp":
                # Current unified C++ API returns time x sensor, F-ordered.
                axes, order = (["time", "sensor"] if data.ndim == 2 else ["time"]), "F"
                if data.ndim == 1 and cfg["grid"]["Nt"] == 1:
                    axes, order = ["sensor"], "C"
            else:
                axes = list("xyz"[: len(cfg["grid"]["N"])]) if final else (["sensor"] if aggregate else ["sensor", "time"])
            units = "Pa" if name.startswith("p") else ("W/m^2" if name.startswith("I") else "m/s")
            nonfinite = int(data.size - np.count_nonzero(np.isfinite(data)))
            info[name] = {
                "path": target.name,
                "shape": list(data.shape),
                "dtype": data.dtype.name,
                "units": units,
                "axes": axes,
                "sensor_order": None if final else order,
                "sha256": file_hash(target),
                "nonfinite_count": nonfinite,
            }
            if name.startswith("u"):
                info[name]["spatial_grid"] = "staggered" if final or name.endswith("_staggered") else "pressure"
                info[name]["time_note"] = "Velocity is staggered in time relative to pressure; see solver conventions."
            if nonfinite:
                notices.append({"code": "NONFINITE_RESULT", "field": name, "message": f"{nonfinite} non-finite values."})
        manifest = {
            "schema_version": 1,
            "status": "warning" if notices else "ok",
            "config": portable["config"],
            "derived": document["derived"],
            "outputs": info,
            "warnings": notices,
            "elapsed_seconds": time.monotonic() - began,
            "versions": {
                "kwave": kwave.__version__,
                "numpy": np.__version__,
                "python": platform.python_version(),
                "binary": (kwave.BINARY_VERSION if binary and options["binary_path"] is None else None),
                "binary_path": str(binary) if binary else None,
                "binary_sha256": file_hash(binary) if binary else None,
            },
        }
        _write_json(root / "manifest.json", manifest)
        emit({"event": "completed", "manifest": str(root / "manifest.json")})
        return manifest
    except Exception as exc:
        _write_json(root / "failure.json", {"status": "error", "message": str(exc)})
        raise


def inspect_run(directory):
    """Read a completed manifest and verify output checksums, shapes and dtypes."""
    root = Path(directory).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") != 1:
        fail("manifest.schema_version", "Unsupported manifest version.")
    for name, meta in manifest["outputs"].items():
        path = (root / meta["path"]).resolve()
        if not path.is_relative_to(root):
            fail("manifest.outputs." + name, "Artifact path must stay inside the run directory.")
        if not path.is_file() or file_hash(path) != meta["sha256"]:
            fail("manifest.outputs." + name, "Output is missing or changed.", "ARTIFACT_CHANGED")
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(data.shape) != meta["shape"] or data.dtype.name != meta["dtype"]:
            fail("manifest.outputs." + name, "Output metadata disagrees with the array.", "ARTIFACT_CHANGED")
    return manifest
