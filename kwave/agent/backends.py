"""Backend selection and runtime availability."""

import os
from pathlib import Path

import kwave
from kwave.errors import KWaveInputError
from kwave.solvers.kspace_solver import cp


def binary_path(options) -> Path | None:
    if options["backend"] != "cpp":
        return None
    if options.get("binary_path"):
        return Path(options["binary_path"])
    suffix = ".exe" if kwave.PLATFORM == "windows" else ""
    backend = "CUDA" if options["device"] == "gpu" else "OMP"
    return kwave.BINARY_PATH / f"kspaceFirstOrder-{backend}{suffix}"


def validate_backend(options) -> None:
    if options["device"] == "gpu" and options["backend"] == "python":
        try:
            if cp is None:
                raise RuntimeError("CuPy is not installed or cannot be loaded")
            if cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("No CUDA devices found")
        except Exception as exc:
            raise KWaveInputError(str(exc), field="options.device", code="BACKEND_UNAVAILABLE") from exc

    binary = binary_path(options)
    if binary is None:
        return
    try:
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise OSError(f"Executable unavailable: {binary}")
    except OSError as exc:
        raise KWaveInputError(str(exc), field="options.binary_path", code="BACKEND_UNAVAILABLE") from exc


def validate_recording(options, record) -> None:
    affected_binary = (
        kwave.PLATFORM == "windows"
        and kwave.BINARY_VERSION == "v1.4.2"
        and options["backend"] == "cpp"
        and options["device"] == "cpu"
        and not options.get("binary_path")
    )
    if affected_binary and set(record) & {"u", "ux", "uy", "uz"}:
        raise KWaveInputError(
            "The bundled Windows CPU binary v1.4.2 returns zeros for pressure-grid velocity. "
            "Use the Python backend, record u_staggered, or supply a corrected binary_path.",
            field="sensor.record",
            code="UNSUPPORTED_FEATURE",
        )
