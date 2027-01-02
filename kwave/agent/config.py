"""Validate and resolve simulation configurations."""

import copy
import hashlib
import inspect
import json
import math
import os
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kwave.agent.backends import validate_backend
from kwave.errors import KWaveInputError, warning_record
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import _normalize_pml, _resolve_dtype, kspaceFirstOrder
from kwave.solvers.cpp_simulation import CppSimulation
from kwave.solvers.validation import validate_medium, validate_simulation
from kwave.utils.checks import check_alpha_mode_cpp_compatible, warn_alpha_power_near_unity_cpp
from kwave.utils.pml import get_optimal_pml_size

SCHEMA_VERSION = 1
MEDIUM_FIELDS = {"sound_speed", "density", "alpha_coeff", "alpha_power", "alpha_mode", "BonA"}
SOURCE_FIELDS = {"p0", "p", "p_mask", "p_mode", "ux", "uy", "uz", "u_mask", "u_mode"}
OPTION_FIELDS = {
    "pml_size",
    "pml_alpha",
    "pml_inside",
    "use_sg",
    "use_kspace",
    "smooth_p0",
    "backend",
    "device",
    "dtype",
    "num_threads",
    "device_num",
    "binary_path",
}


def fail(field, message, code="INVALID_INPUT", value=None):
    raise KWaveInputError(message, field=field, code=code, value=value)


def validate_fields(obj, allowed, field):
    if not isinstance(obj, dict):
        fail(field, "Expected an object.")
    extra = set(obj) - allowed
    if extra:
        fail(field, f"Unknown fields: {sorted(extra)}", code="UNKNOWN_FIELD")


def parse_integer(value, field, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        fail(field, f"Expected an integer >= {minimum}.", value=value)
    return int(value)


def parse_number(value, field, minimum=0, strict=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        fail(field, "Expected a finite number.", value=value)
    if value < minimum or (strict and value == minimum):
        fail(field, f"Expected a number {'>' if strict else '>='} {minimum}.", value=value)
    return value


def _file_digest(path):
    attempt = 0
    while True:
        try:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        except PermissionError:
            attempt += 1
            if attempt == 50:
                raise
            time.sleep(0.01)


def _save_array(value, directory, field):
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, value, allow_pickle=False)
        digest = _file_digest(temporary)
        target = directory / (digest + ".npy")
        if not target.exists():
            try:
                # Windows rename preserves a concurrent writer's file instead of
                # replacing it while another planner may be reading it.
                os.rename(temporary, target)
            except (FileExistsError, PermissionError):
                pass
        if _file_digest(target) != digest:
            fail(field, f"Existing array file was modified: {target}", "INVALID_ARRAY")
        return {"path": str(target)}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_arrays(value, directory, field="config"):
    if isinstance(value, dict):
        return {key: save_arrays(item, directory, field + "." + key) for key, item in value.items() if item is not None}
    if isinstance(value, np.ndarray):
        return _save_array(value, directory, field)
    return value


def load_array(value, field, base):
    if isinstance(value, dict):
        validate_fields(value, {"path"}, field)
        if not isinstance(value.get("path"), str):
            fail(field, "Array references require a path string.")
        path = (base / value["path"]).resolve()
        if not path.is_file():
            fail(field, f"Array file does not exist: {path}", "MISSING_ARRAY")
        try:
            data = np.load(path, allow_pickle=False)
        except (ValueError, OSError) as exc:
            fail(field, f"Cannot load numeric .npy array: {exc}", "INVALID_ARRAY")
        if not isinstance(data, np.ndarray):
            data.close()
            fail(field, "Only .npy arrays are supported.", "INVALID_ARRAY")
        encoded = {"path": str(path)}
    else:
        try:
            data = np.asarray(value)
        except (ValueError, TypeError) as exc:
            fail(field, f"Invalid numeric array: {exc}", "INVALID_ARRAY")
        encoded = data.item() if data.ndim == 0 else data
    if data.dtype.kind not in "biuf" or not np.all(np.isfinite(data)):
        fail(field, "Expected finite real numeric values.", "INVALID_ARRAY")
    if data.size == 0:
        fail(field, "Empty arrays are not supported.", "INVALID_ARRAY")
    return data, encoded


@dataclass(frozen=True)
class ResolvedSimulation:
    """Resolved configuration with separately accessible validation warnings."""

    _json: str
    _warnings_json: str = "[]"

    @property
    def warnings(self) -> list[dict]:
        return json.loads(self._warnings_json)

    def to_dict(self) -> dict:
        return json.loads(self._json)

    def to_json(self) -> str:
        return self._json


def _load(config):
    if isinstance(config, ResolvedSimulation):
        return config.to_dict(), Path.cwd()
    if isinstance(config, (str, Path)):
        path = Path(config).resolve()
        try:
            config = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeError) as exc:
            fail("config", f"Invalid JSON: {exc}", "INVALID_JSON")
        base = path.parent
    else:
        base = Path.cwd()
        config = copy.deepcopy(config)
    return config, base


def _prepare_medium(raw_medium, N, base):
    validate_fields(raw_medium, MEDIUM_FIELDS, "medium")
    if "sound_speed" not in raw_medium:
        fail("medium.sound_speed", "Sound speed in m/s is required.")
    medium_parameters, medium_config = {}, {}
    for name, val in raw_medium.items():
        if name == "alpha_mode":
            if val not in ("no_absorption", "no_dispersion", "stokes", None):
                fail("medium.alpha_mode", "Unknown absorption mode.")
            medium_parameters[name] = medium_config[name] = val
            continue
        if val is None:
            continue
        data, encoded = load_array(val, "medium." + name, base)
        if name == "alpha_power":
            if data.size != 1:
                fail("medium.alpha_power", "Absorption exponent must be scalar.")
        elif data.size != 1 and data.shape != tuple(N):
            fail("medium." + name, "Medium arrays must have exactly grid.N shape.", "SHAPE_MISMATCH")
        medium_parameters[name] = data.item() if data.size == 1 else data
        medium_config[name] = encoded
    medium_parameters.setdefault("density", 1000.0)
    medium_config.setdefault("density", 1000.0)
    if medium_parameters.get("alpha_coeff") is not None and medium_parameters.get("alpha_power") is None:
        fail("medium.alpha_power", "alpha_power is required with alpha_coeff.")
    medium = kWaveMedium(**medium_parameters)
    return medium, medium_config


def _prepare_options(raw_options, grid, base):
    validate_fields(raw_options, OPTION_FIELDS, "options")
    signature = inspect.signature(kspaceFirstOrder)
    options = {name: signature.parameters[name].default for name in sorted(OPTION_FIELDS)}
    options.update(raw_options)
    if options["backend"] not in ("python", "cpp"):
        fail("options.backend", "Expected python or cpp.")
    if options["device"] not in ("cpu", "gpu"):
        fail("options.device", "Expected cpu or gpu.")
    for name in ("pml_inside", "use_sg", "use_kspace", "smooth_p0"):
        if not isinstance(options[name], bool):
            fail("options." + name, "Expected a boolean.")
    try:
        options["dtype"] = np.dtype(_resolve_dtype(options["dtype"])).name
        pml = options["pml_size"]
        if isinstance(pml, str) and pml.lower() == "auto":
            pml = [int(p) for p in get_optimal_pml_size(grid)]
        options["pml_size"] = [parse_integer(v, "options.pml_size", 0) for v in _normalize_pml(pml, grid.dim)]
        options["pml_alpha"] = [
            parse_number(v, "options.pml_alpha", strict=False) for v in _normalize_pml(options["pml_alpha"], grid.dim, "pml_alpha")
        ]
    except (TypeError, ValueError) as exc:
        if isinstance(exc, KWaveInputError):
            raise
        fail("options", str(exc))
    for name, minimum in (("num_threads", 1), ("device_num", 0)):
        if options[name] is not None:
            parse_integer(options[name], "options." + name, minimum)
    if options["binary_path"] is not None:
        if not isinstance(options["binary_path"], str):
            fail("options.binary_path", "Expected an executable path.")
        options["binary_path"] = str((base / options["binary_path"]).resolve())
    return options


def _prepare_source(raw_source, N, base):
    validate_fields(raw_source, SOURCE_FIELDS, "source")
    source = kSource()
    source_config = {}
    for name, val in raw_source.items():
        if val is None:
            continue
        if name.endswith("_mode"):
            if val not in ("additive", "additive-no-correction", "dirichlet"):
                fail("source." + name, "Unknown source mode.")
            setattr(source, name, val)
            source_config[name] = val
            continue
        data, encoded = load_array(val, "source." + name, base)
        if name in ("p0", "p_mask", "u_mask") and data.shape != tuple(N):
            fail("source." + name, "Source spatial arrays must have exactly grid.N shape.", "SHAPE_MISMATCH")
        if name.endswith("_mask") and not np.all((data == 0) | (data == 1)):
            fail("source." + name, "Only binary source masks are supported.", "UNSUPPORTED_FEATURE")
        if name in ("uy", "uz") and "xyz".index(name[-1]) >= len(N):
            fail("source." + name, "Velocity component is outside the grid dimensionality.")
        setattr(source, name, data)
        source_config[name] = encoded
    for name in ("p_mode", "u_mode"):
        mode = raw_source.get(name) or "additive"
        setattr(source, name, mode)
        signals = ("p",) if name == "p_mode" else ("ux", "uy", "uz")
        if any(getattr(source, component, None) is not None for component in signals):
            source_config[name] = mode
        else:
            source_config.pop(name, None)
    _validate_source_signals(source)
    return source, source_config


def _validate_source_signals(source):
    for name in ("p", "ux", "uy", "uz"):
        signal = getattr(source, name, None)
        if signal is None:
            continue
        mask = getattr(source, "p_mask" if name == "p" else "u_mask", None)
        if mask is None or not np.any(mask):
            fail("source." + name, "Time-varying sources require a nonempty binary mask.")
        if signal.ndim not in (1, 2) or (signal.ndim == 2 and signal.shape[0] not in (1, int(np.count_nonzero(mask)))):
            fail("source." + name, "Signal shape must be (time,) or (1 or n_source, time).", "SHAPE_MISMATCH")


def _prepare_grid(grid_config):
    validate_fields(grid_config, {"N", "spacing", "Nt", "dt", "cfl", "t_end"}, "grid")
    N = grid_config.get("N")
    if not isinstance(N, list) or not 1 <= len(N) <= 3:
        fail("grid.N", "Supply one to three grid dimensions.")
    N = [parse_integer(n, "grid.N", 3) for n in N]
    spacing = grid_config.get("spacing")
    if not isinstance(spacing, list) or len(spacing) != len(N):
        fail("grid.spacing", "Supply one spacing in metres per dimension.")
    spacing = [parse_number(d, "grid.spacing") for d in spacing]
    grid = kWaveGrid(N, spacing)
    return grid


def _set_time(grid, grid_config, medium):
    if "Nt" in grid_config or "dt" in grid_config:
        if "cfl" in grid_config or "t_end" in grid_config:
            fail("grid", "Use Nt/dt or cfl/t_end, not both.")
        grid.setTime(parse_integer(grid_config.get("Nt"), "grid.Nt"), parse_number(grid_config.get("dt"), "grid.dt"))
    else:
        cfl = parse_number(grid_config.get("cfl", 0.3), "grid.cfl")
        t_end = grid_config.get("t_end")
        if t_end is not None:
            parse_number(t_end, "grid.t_end")
        grid.makeTime(medium.sound_speed, cfl=cfl, t_end=t_end)


def _prepare_sensor_mask(raw_sensor, grid, base):
    N = [int(n) for n in grid.N]
    spacing = grid.spacing
    if raw_sensor.get("mask") is None:
        mask = np.ones(N, dtype=bool)
        mask_enc = None
    else:
        mask, mask_enc = load_array(raw_sensor["mask"], "sensor.mask", base)
        if mask.ndim == 0:
            if mask.item() not in (0, 1):
                fail("sensor.mask", "Scalar sensor masks must be boolean or 0/1.")
            mask = np.full(N, bool(mask.item()))
            if not isinstance(mask_enc, dict):
                mask_enc = mask
    cartesian = mask.ndim == 2 and mask.shape[0] == len(N)
    if cartesian:
        for axis, (n, d) in enumerate(zip(N, spacing)):
            if np.any(mask[axis] < -(n // 2) * d) or np.any(mask[axis] > (n - 1 - n // 2) * d):
                fail("sensor.mask", "Cartesian sensor coordinates must lie inside the user grid.")
        count = mask.shape[1]
    else:
        if mask.shape != tuple(N):
            fail("sensor.mask", "Binary sensor mask must have grid.N shape.", "SHAPE_MISMATCH")
        if not np.all((mask == 0) | (mask == 1)):
            fail("sensor.mask", "Binary sensor mask values must be 0 or 1.")
        count = int(np.count_nonzero(mask))
    if count == 0:
        fail("sensor.mask", "At least one sensor point is required.")
    return mask, mask_enc, cartesian


def _expand_record(record, ndim):
    if not isinstance(record, list) or not record or not all(isinstance(v, str) for v in record):
        fail("sensor.record", "Expected a nonempty list of field names.")
    components = ["u" + a for a in "xyz"[:ndim]]
    expanded_record = set()
    for name in record:
        if name == "u" or name.startswith("u_"):
            expanded_record.update(c + name[1:] for c in components)
        elif name in ("I", "I_avg"):
            expanded_record.update("I" + a + name[1:] for a in "xyz"[:ndim])
        else:
            expanded_record.add(name)
    allowed = {v + suffix for v in ["p"] + components for suffix in ("", "_max", "_min", "_rms", "_final")}
    allowed.update(c + suffix for c in components for suffix in ("_staggered", "_non_staggered"))
    allowed.update("I" + a + suffix for a in "xyz"[:ndim] for suffix in ("", "_avg"))
    if expanded_record - allowed:
        fail("sensor.record", f"Unsupported fields: {sorted(expanded_record - allowed)}", "UNSUPPORTED_FEATURE")
    return sorted(expanded_record)


def _prepare_sensor(raw_sensor, grid, base):
    validate_fields(raw_sensor, {"mask", "record", "record_start_index"}, "sensor")
    mask, encoded, cartesian = _prepare_sensor_mask(raw_sensor, grid, base)
    record = _expand_record(raw_sensor.get("record", ["p"]), grid.dim)
    start = parse_integer(raw_sensor.get("record_start_index", 1), "sensor.record_start_index")
    if start > grid.Nt:
        fail("sensor.record_start_index", "Recording must start within Nt.")
    sensor = kSensor(mask=mask, record=record)
    sensor.record_start_index = start
    return sensor, {"mask": encoded, "record": record, "record_start_index": start}, cartesian


def _validate_backend_configuration(options, grid, medium, source, sensor, cartesian):
    if options["backend"] == "cpp":
        if grid.dim == 1 or cartesian:
            fail("sensor", "C++ requires 2D/3D binary sensor masks.", "UNSUPPORTED_FEATURE")
        try:
            CppSimulation(
                grid, medium, source, sensor, pml_size=options["pml_size"], pml_alpha=options["pml_alpha"], use_sg=options["use_sg"]
            )
        except ValueError as exc:
            fail("sensor.record", str(exc), "UNSUPPORTED_FEATURE")
        if options["dtype"] != "float64" or not options["use_kspace"]:
            fail("options", "C++ ignores dtype/use_kspace overrides; use defaults or the Python backend.", "UNSUPPORTED_FEATURE")
        check_alpha_mode_cpp_compatible(medium)
        warn_alpha_power_near_unity_cpp(medium)
    elif any(options[v] is not None for v in ("binary_path", "num_threads", "device_num")):
        fail("options", "binary_path, num_threads and device_num apply only to C++.", "UNSUPPORTED_FEATURE")


def _prepare_objects(config, base):
    validate_fields(config, {"schema_version", "grid", "medium", "source", "sensor", "options"}, "config")
    if config.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        fail("schema_version", "Unsupported config schema version.")
    grid_config = config.get("grid", {})
    grid = _prepare_grid(grid_config)
    medium, medium_config = _prepare_medium(config.get("medium", {}), grid.N, base)
    validate_medium(medium, grid)
    _set_time(grid, grid_config, medium)
    options = _prepare_options(config.get("options", {}), grid, base)
    source, source_config = _prepare_source(config.get("source", {}), grid.N, base)
    sensor, sensor_config, cartesian = _prepare_sensor(config.get("sensor", {}), grid, base)
    _validate_backend_configuration(options, grid, medium, source, sensor, cartesian)
    validate_simulation(grid, medium, source, sensor, pml_size=options["pml_size"])
    resolved = {
        "schema_version": SCHEMA_VERSION,
        "grid": {"N": [int(n) for n in grid.N], "spacing": [float(d) for d in grid.spacing], "Nt": int(grid.Nt), "dt": float(grid.dt)},
        "medium": medium_config,
        "source": source_config,
        "sensor": sensor_config,
        "options": options,
    }
    return resolved, (grid, medium, source, sensor), cartesian


def _prepare_simulation(config, base):
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            resolved, objects, cartesian = _prepare_objects(config, base)
        except Exception as exc:
            exc.kwave_warnings = _planning_warnings(captured)
            raise
    return resolved, objects, _planning_warnings(captured), cartesian


def _planning_warnings(captured):
    return list({str(w.message): warning_record(w.message) for w in captured}.values())


def plan(config, *, array_dir=None) -> ResolvedSimulation:
    """Resolve a mapping or JSON file without time stepping.

    Inline arrays are saved in array_dir (default: <config stem>.arrays or
    cwd/kwpy-arrays). Warnings are available on the returned object.
    """
    if array_dir is None:
        array_dir = Path(config).resolve().with_suffix(".arrays") if isinstance(config, (str, Path)) else Path.cwd() / "kwpy-arrays"
    array_dir = Path(array_dir).resolve()
    raw, base = _load(config)
    try:
        resolved, _, notices, _ = _prepare_simulation(raw, base)
    except KWaveInputError:
        raise
    except (ValueError, TypeError, AssertionError) as exc:
        error = KWaveInputError(str(exc), field="config")
        error.kwave_warnings = getattr(exc, "kwave_warnings", [])
        raise error from exc
    try:
        validate_backend(resolved["options"])
        resolved = save_arrays(resolved, array_dir)
    except Exception as exc:
        exc.kwave_warnings = notices
        raise
    return ResolvedSimulation(
        json.dumps(resolved, allow_nan=False, sort_keys=True),
        json.dumps(notices, allow_nan=False),
    )
