"""Stateless simulation planning shared by Python users and kwpy.

Array inputs are JSON lists, scalars, or {"path": "array.npy"} references.
Planning hashes referenced arrays; execution rejects changed inputs.
"""

import copy
import hashlib
import inspect
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kwave.errors import KWaveInputError, KWaveWarning
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import _normalize_pml, _resolve_dtype, kspaceFirstOrder
from kwave.solvers.validation import validate_simulation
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


def keys(obj, allowed, field):
    if not isinstance(obj, dict):
        fail(field, "Expected an object.")
    extra = set(obj) - allowed
    if extra:
        fail(field, f"Unknown fields: {sorted(extra)}", code="UNKNOWN_FIELD")


def integer(value, field, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        fail(field, f"Expected an integer >= {minimum}.", value=value)
    return int(value)


def number(value, field, minimum=0, strict=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        fail(field, "Expected a finite number.", value=value)
    if value < minimum or (strict and value == minimum):
        fail(field, f"Expected a number {'>' if strict else '>='} {minimum}.", value=value)
    return value


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array(value, field, base):
    """Return validated numeric data and its JSON representation."""
    if isinstance(value, dict):
        keys(value, {"path", "sha256"}, field)
        if not isinstance(value.get("path"), str):
            fail(field, "Array references require a path string.")
        path = (base / value["path"]).resolve()
        if not path.is_file():
            fail(field, f"Array file does not exist: {path}", "MISSING_ARRAY")
        digest = file_hash(path)
        if value.get("sha256", digest) != digest:
            fail(field, f"Input changed since planning: {path}", "INPUT_CHANGED")
        try:
            data = np.load(path, allow_pickle=False)
            if not isinstance(data, np.ndarray):
                data.close()
                fail(field, "Only .npy arrays are supported.")
        except (ValueError, OSError) as exc:
            fail(field, f"Cannot load numeric .npy array: {exc}", "INVALID_ARRAY")
        encoded = {"path": str(path), "sha256": digest}
    else:
        try:
            data = np.asarray(value)
        except (ValueError, TypeError) as exc:
            fail(field, f"Invalid numeric array: {exc}", "INVALID_ARRAY")
        encoded = data.tolist()
    if data.dtype.kind not in "biuf" or not np.all(np.isfinite(data)):
        fail(field, "Expected finite real numeric values.", "INVALID_ARRAY")
    if data.size == 0:
        fail(field, "Empty arrays are not supported.", "INVALID_ARRAY")
    return data, encoded


@dataclass(frozen=True)
class ResolvedSimulation:
    """Immutable JSON snapshot. Use to_dict()/to_json() to serialize a plan.

    Referenced .npy files are hash-checked again before execution.
    """

    _json: str

    def to_dict(self):
        return json.loads(self._json)

    def to_json(self):
        return self._json


def _load(config):
    if isinstance(config, ResolvedSimulation):
        return config.to_dict()["config"], Path.cwd()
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
    if isinstance(config, dict) and "config" in config:
        keys(config, {"schema_version", "config", "derived", "warnings"}, "plan")
        if config.get("schema_version") != SCHEMA_VERSION:
            fail("schema_version", "Unsupported plan schema version.")
        config = config["config"]
    return config, base


def _prepare(config, base):
    keys(config, {"schema_version", "grid", "medium", "source", "sensor", "options"}, "config")
    if config.get("schema_version", 1) != SCHEMA_VERSION:
        fail("schema_version", "Unsupported config schema version.")
    g = config.get("grid", {})
    keys(g, {"N", "spacing", "Nt", "dt", "cfl", "t_end"}, "grid")
    N = g.get("N")
    if not isinstance(N, list) or not 1 <= len(N) <= 3:
        fail("grid.N", "Supply one to three grid dimensions.")
    N = [integer(n, "grid.N", 3) for n in N]
    spacing = g.get("spacing")
    if not isinstance(spacing, list) or len(spacing) != len(N):
        fail("grid.spacing", "Supply one spacing in metres per dimension.")
    spacing = [number(d, "grid.spacing") for d in spacing]
    grid = kWaveGrid(N, spacing)
    raw_medium = config.get("medium", {})
    keys(raw_medium, MEDIUM_FIELDS, "medium")
    if "sound_speed" not in raw_medium:
        fail("medium.sound_speed", "Sound speed in m/s is required.")
    m, encoded_m = {}, {}
    for name, val in raw_medium.items():
        if name == "alpha_mode":
            if val not in ("no_absorption", "no_dispersion", "stokes", None):
                fail("medium.alpha_mode", "Unknown absorption mode.")
            m[name] = encoded_m[name] = val
            continue
        if val is None:
            continue
        data, enc = array(val, "medium." + name, base)
        if name == "alpha_power":
            if data.size != 1:
                fail("medium.alpha_power", "Absorption exponent must be scalar.")
        elif data.size != 1 and data.shape != tuple(N):
            fail("medium." + name, "Medium arrays must have exactly grid.N shape.", "SHAPE_MISMATCH")
        m[name] = data.item() if data.size == 1 else data
        encoded_m[name] = enc
    # Materialize solver defaults rather than relying on backend-specific defaults.
    m.setdefault("density", 1000.0)
    encoded_m.setdefault("density", 1000.0)
    for name in ("alpha_coeff", "alpha_power", "alpha_mode", "BonA"):
        encoded_m.setdefault(name, None)
    if m.get("alpha_coeff") is not None and m.get("alpha_power") is None:
        fail("medium.alpha_power", "alpha_power is required with alpha_coeff.")
    medium = kWaveMedium(**m)
    if "Nt" in g or "dt" in g:
        if "cfl" in g or "t_end" in g:
            fail("grid", "Use Nt/dt or cfl/t_end, not both.")
        grid.setTime(integer(g.get("Nt"), "grid.Nt"), number(g.get("dt"), "grid.dt"))
    else:
        cfl = number(g.get("cfl", 0.3), "grid.cfl")
        t_end = g.get("t_end")
        if t_end is not None:
            number(t_end, "grid.t_end")
        grid.makeTime(medium.sound_speed, cfl=cfl, t_end=t_end)
    raw_options = config.get("options", {})
    keys(raw_options, OPTION_FIELDS, "options")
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
        options["pml_size"] = [integer(v, "options.pml_size", 0) for v in _normalize_pml(pml, len(N))]
        options["pml_alpha"] = [
            number(v, "options.pml_alpha", strict=False) for v in _normalize_pml(options["pml_alpha"], len(N), "pml_alpha")
        ]
    except (TypeError, ValueError) as exc:
        if isinstance(exc, KWaveInputError):
            raise
        fail("options", str(exc))
    for name, minimum in (("num_threads", 1), ("device_num", 0)):
        if options[name] is not None:
            integer(options[name], "options." + name, minimum)
    if options["binary_path"] is not None:
        if not isinstance(options["binary_path"], str):
            fail("options.binary_path", "Expected an executable path.")
        options["binary_path"] = str((base / options["binary_path"]).resolve())
    raw_source = config.get("source", {})
    keys(raw_source, SOURCE_FIELDS, "source")
    source = kSource()
    encoded_s = {name: None for name in sorted(SOURCE_FIELDS)}
    for name, val in raw_source.items():
        if val is None:
            continue
        if name.endswith("_mode"):
            if val not in ("additive", "additive-no-correction", "dirichlet"):
                fail("source." + name, "Unknown source mode.")
            setattr(source, name, val)
            encoded_s[name] = val
            continue
        data, enc = array(val, "source." + name, base)
        if name in ("p0", "p_mask", "u_mask") and data.shape != tuple(N):
            fail("source." + name, "Source spatial arrays must have exactly grid.N shape.", "SHAPE_MISMATCH")
        if name.endswith("_mask") and not np.all((data == 0) | (data == 1)):
            fail("source." + name, "Only binary source masks are supported.", "UNSUPPORTED_FEATURE")
        if name in ("uy", "uz") and "xyz".index(name[-1]) >= len(N):
            fail("source." + name, "Velocity component is outside the grid dimensionality.")
        setattr(source, name, data)
        encoded_s[name] = enc
    for name in ("p_mode", "u_mode"):
        mode = raw_source.get(name) or "additive"
        setattr(source, name, mode)
        encoded_s[name] = mode
    for name in ("p", "ux", "uy", "uz"):
        signal = getattr(source, name, None)
        if signal is None:
            continue
        mask = getattr(source, "p_mask" if name == "p" else "u_mask", None)
        if mask is None or not np.any(mask):
            fail("source." + name, "Time-varying sources require a nonempty binary mask.")
        if signal.ndim not in (1, 2) or (signal.ndim == 2 and signal.shape[0] not in (1, int(np.count_nonzero(mask)))):
            fail("source." + name, "Signal shape must be (time,) or (1 or n_source, time).", "SHAPE_MISMATCH")
    raw_sensor = config.get("sensor", {})
    keys(raw_sensor, {"mask", "record", "record_start_index"}, "sensor")
    if raw_sensor.get("mask") is None:
        mask, mask_enc = np.ones(N, dtype=bool), None
    else:
        mask, mask_enc = array(raw_sensor["mask"], "sensor.mask", base)
        if mask.size == 1:
            mask = np.full(N, bool(mask.item()))
            mask_enc = bool(mask.flat[0])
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
    record = raw_sensor.get("record", ["p"])
    if not isinstance(record, list) or not record or not all(isinstance(v, str) for v in record):
        fail("sensor.record", "Expected a nonempty list of field names.")
    components = ["u" + a for a in "xyz"[: len(N)]]
    expanded_record = set()
    for name in record:
        if name == "u" or name.startswith("u_"):
            expanded_record.update(c + name[1:] for c in components)
        elif name in ("I", "I_avg"):
            expanded_record.update("I" + a + name[1:] for a in "xyz"[: len(N)])
        else:
            expanded_record.add(name)
    allowed = {v + suffix for v in ["p"] + components for suffix in ("", "_max", "_min", "_rms", "_final")}
    allowed.update(c + "_staggered" for c in components)
    allowed.update("I" + a + suffix for a in "xyz"[: len(N)] for suffix in ("", "_avg"))
    if expanded_record - allowed:
        fail("sensor.record", f"Unsupported fields: {sorted(expanded_record - allowed)}", "UNSUPPORTED_FEATURE")
    start = integer(raw_sensor.get("record_start_index", 1), "sensor.record_start_index")
    if start > grid.Nt:
        fail("sensor.record_start_index", "Recording must start within Nt.")
    if options["pml_inside"] and any(v.endswith("_final") for v in expanded_record):
        fail("sensor.record", "Current solver crops final fields even with inside PML; use outside PML.", "UNSUPPORTED_FEATURE")
    if any(v.endswith("_final") for v in expanded_record) and any(
        a == 0 and p > 0 for a, p in zip(options["pml_alpha"], options["pml_size"])
    ):
        fail("options.pml_alpha", "Current final-field cropping requires nonzero PML alpha on padded axes.", "UNSUPPORTED_FEATURE")
    if len(N) == 1 and not options["pml_inside"] and any(v.endswith(("_max", "_min", "_rms", "_avg")) for v in expanded_record):
        fail(
            "sensor.record",
            "Current 1D outside-PML aggregate cropping is unsupported; use inside PML or time series.",
            "UNSUPPORTED_FEATURE",
        )
    sensor = kSensor(mask=mask, record=sorted(expanded_record))
    sensor.record_start_index = start
    # Do not silently expose known C++ features that the unified API ignores.
    if options["backend"] == "cpp":
        if len(N) == 1 or cartesian or expanded_record != {"p"} or start != 1:
            fail("sensor", "C++ currently supports 2D/3D binary pressure sensors starting at step 1.", "UNSUPPORTED_FEATURE")
        if any(getattr(source, v, None) is not None for v in ("p", "ux", "uy", "uz")):
            fail("source", "C++ time-varying source scaling is unresolved upstream; use the Python backend.", "UNSUPPORTED_FEATURE")
        if options["dtype"] != "float64" or not options["use_kspace"]:
            fail("options", "C++ ignores dtype/use_kspace overrides; use defaults or the Python backend.", "UNSUPPORTED_FEATURE")
        if count == int(grid.Nt):
            fail("sensor.mask", "Current C++ output ordering is ambiguous when sensor count equals Nt.", "UNSUPPORTED_FEATURE")
        sensor.record = None
        from kwave.utils.checks import check_alpha_mode_cpp_compatible

        check_alpha_mode_cpp_compatible(medium)
    elif any(options[v] is not None for v in ("binary_path", "num_threads", "device_num")):
        fail("options", "binary_path, num_threads and device_num apply only to C++.", "UNSUPPORTED_FEATURE")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        validate_simulation(grid, medium, source, sensor, pml_size=options["pml_size"])
    notices = [
        w.message.to_dict() if isinstance(w.message, KWaveWarning) else {"code": "SIMULATION_WARNING", "message": str(w.message)}
        for w in captured
    ]
    resolved = {
        "schema_version": 1,
        "grid": {"N": N, "spacing": spacing, "Nt": int(grid.Nt), "dt": float(grid.dt)},
        "medium": encoded_m,
        "source": encoded_s,
        "sensor": {"mask": mask_enc, "record": sorted(expanded_record), "record_start_index": start},
        "options": options,
    }
    return resolved, (grid, medium, source, sensor), notices, count, cartesian


def plan(config):
    """Validate input without time stepping; return an immutable resolved plan.

    Accept a mapping, JSON file path, or ResolvedSimulation. Array reference paths
    resolve relative to the JSON file, and against cwd for mappings.
    Resource estimates are estimates, not an allocation guarantee.
    """
    raw, base = _load(config)
    try:
        resolved, objects, notices, count, cartesian = _prepare(raw, base)
    except KWaveInputError:
        raise
    except (ValueError, TypeError, AssertionError) as exc:
        fail("config", str(exc))
    from kwave.agent.artifacts import _availability

    _availability(resolved["options"])
    grid, _, _, sensor = objects
    opts = resolved["options"]
    expanded = [int(n + (0 if opts["pml_inside"] else 2 * p)) for n, p in zip(grid.N, opts["pml_size"])]
    fields = resolved["sensor"]["record"]
    ndim = len(expanded)
    nt = int(grid.Nt) - sensor.record_start_index + 1
    itemsize = np.dtype(opts["dtype"]).itemsize if opts["backend"] == "python" else 4
    bases = set()
    output_elements = 0
    for f in fields:
        if f.endswith("_final"):
            output_elements += math.prod(int(n) for n in grid.N)
        elif f.startswith("I"):
            bases.update(["p"] + ["u" + a for a in "xyz"[:ndim]])
            output_elements += count if f.endswith("_avg") else count * nt
        elif f.endswith(("_max", "_min", "_rms")):
            bases.add(f.rsplit("_", 1)[0])
            output_elements += count
        else:
            bases.add(f)
            output_elements += count * nt
    recorded_bytes = count * nt * len(bases) * itemsize
    # Real fields, material coefficients, complex FFT operators and temporaries.
    working_bytes = math.prod(expanded) * (20 + 12 * ndim) * itemsize
    input_bytes = sum(np.asarray(value).nbytes for obj in objects[1:] for value in vars(obj).values() if isinstance(value, np.ndarray))
    derived = {
        "expanded_N": expanded,
        "sensor_points": count,
        "recorded_time_points": nt,
        "sensor_order": ("F" if int(grid.Nt) > 1 else "C") if opts["backend"] == "cpp" else ("input_coordinates" if cartesian else "C"),
        "cfl": float(np.max(objects[1].sound_speed) * grid.dt / min(grid.spacing)),
        "memory": {
            "input_bytes": input_bytes,
            "working_estimate_bytes": working_bytes,
            "recording_bytes": recorded_bytes,
            "output_estimate_bytes": output_elements * itemsize,
            "total_estimate_bytes": input_bytes + working_bytes + recorded_bytes + output_elements * itemsize,
            "assumptions": "Expanded grid, real/complex work arrays, retained time series for aggregates, and output copies. "
            "Excludes allocator/FFT-library overhead; not a peak-memory guarantee.",
        },
        "runtime_estimate_seconds": None,
    }
    return ResolvedSimulation(
        json.dumps({"schema_version": 1, "config": resolved, "derived": derived, "warnings": notices}, allow_nan=False, sort_keys=True)
    )
