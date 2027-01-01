"""
Clean C++ backend for kspaceFirstOrder().

Handles HDF5 serialization and C++ binary execution without
depending on kWaveSimulation or the legacy options classes.
"""

import os
import re
import shutil
import stat
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.utils.cuda import get_min_compute_capability, user_warning_stacklevel
from kwave.utils.io import write_attributes, write_matrix

# Minimum CUDA compute capability supported by the bundled C++ binary.
# CUDA Toolkit 13.0 removed Maxwell/Pascal/Volta (sm < 7.5).
_MIN_SUPPORTED_COMPUTE_CAPABILITY = (7, 5)

# Source injection mode mapping (shared by pressure and velocity sources)
_SOURCE_MODE_MAP = {"dirichlet": 0, "additive-no-correction": 1, "additive": 2}

# sensor.record field (Python-backend naming: "u" / "u_non_staggered" are non-staggered) -> binary output flag
_RECORD_FLAGS = {"p": "--p_raw", "u": "--u_non_staggered_raw", "u_staggered": "--u_raw", "u_final": "--u_final"}
_RECORD_FLAGS["u_non_staggered"] = "--u_non_staggered_raw"
_RECORD_FLAGS |= {k: f"--{k}" for k in ("p_max", "p_min", "p_rms", "p_final", "p_max_all", "p_min_all")}
# binary dataset -> Python-backend field name
_RENAME = {f"u{a}{old}": f"u{a}{new}" for a in "xyz" for old, new in (("", "_staggered"), ("_non_staggered", ""))}


_U_NON_STAGGERED_ALIASES = frozenset({"u_non_staggered", "ux_non_staggered", "uy_non_staggered", "uz_non_staggered"})


def _warn_u_non_staggered_aliases(record):
    if _U_NON_STAGGERED_ALIASES.intersection(record):
        warnings.warn(
            "sensor.record fields u_non_staggered / ux_non_staggered / uy_non_staggered / uz_non_staggered "
            'are deprecated aliases; use "u" / "ux" / "uy" / "uz" instead (removed in v1.0.0).',
            DeprecationWarning,
            stacklevel=user_warning_stacklevel(),
        )


def _expand_record(record, ndim):
    """Expand shorthand record fields to per-axis fields.

    Returns the set of fields the caller actually requested (after expansion).
    Matches the Python backend's expansion logic for the flags the C++ backend supports.
    """
    record = set(record)
    axes = "xyz"[:ndim]
    # Expand "u" → "ux", "uy", ("uz" in 3D)
    if "u" in record:
        record.discard("u")
        record.update(f"u{a}" for a in axes)
    # Expand velocity shorthands with suffixes (matches Python backend)
    for suffix in ("_staggered", "_final", "_non_staggered"):
        if f"u{suffix}" in record:
            record.discard(f"u{suffix}")
            record.update(f"u{a}{suffix}" for a in axes)
    return record


def _record_flags(sensor, Nt):
    record = getattr(sensor, "record", None) or ["p"]
    record = [record] if isinstance(record, str) else record
    _warn_u_non_staggered_aliases(record)
    if bad := [r for r in record if re.sub("^u[xyz]", "u", r) not in _RECORD_FLAGS]:
        raise ValueError(f"sensor.record fields {bad} are not supported by backend='cpp'; use backend='python'.")
    flags = sorted({_RECORD_FLAGS[re.sub("^u[xyz]", "u", r)] for r in record})
    start = getattr(sensor, "record_start_index", None)
    start = 1 if start is None else int(start)  # 1-based, as in the Python backend
    if not 1 <= start <= Nt:
        raise ValueError(f"sensor.record_start_index must be between 1 and Nt ({Nt}), got {start}")
    return flags + ["-s", str(start)]


class CppSimulation:
    """Serialize simulation to HDF5 and run the C++ k-Wave binary."""

    flags = ()  # binary output flags; set from sensor.record in __init__

    def __init__(self, kgrid, medium, source, sensor, *, pml_size, pml_alpha, use_sg=True):
        self.kgrid = kgrid
        self.medium = medium
        self.source = source
        self.sensor = sensor
        self.pml_size = pml_size  # per-dimension tuple
        self.pml_alpha = pml_alpha  # per-dimension tuple
        self.use_sg = use_sg
        self.ndim = kgrid.dim
        self.flags = _record_flags(sensor, int(kgrid.Nt))
        # Track requested fields (with shorthand expansion) to filter output
        record = getattr(sensor, "record", None) or ["p"]
        record = [record] if isinstance(record, str) else list(record)
        self._requested_record = _expand_record(record, kgrid.dim)

    def prepare(self, data_path=None):
        """Write HDF5 input file. Returns (input_file, output_file)."""
        if data_path is None:
            data_path = tempfile.mkdtemp(prefix="kwave_")
        os.makedirs(data_path, exist_ok=True)

        input_file = os.path.join(data_path, "kwave_input.h5")
        output_file = os.path.join(data_path, "kwave_output.h5")

        if os.path.exists(input_file):
            raise FileExistsError(
                f"{input_file!r} already exists. Delete it or choose a different data_path to avoid overwriting previous simulation inputs."
            )

        self._write_hdf5(input_file)
        return input_file, output_file

    def run(self, *, device="cpu", num_threads=None, device_num=None, quiet=False, debug=False, data_path=None, binary_path=None):
        import warnings

        cleanup = data_path is None
        input_file, output_file = self.prepare(data_path=data_path)
        data_dir = os.path.dirname(input_file)
        try:
            self._execute(
                input_file,
                output_file,
                device=device,
                num_threads=num_threads,
                device_num=device_num,
                quiet=quiet,
                debug=debug,
                binary_path=binary_path,
            )
            result = self._parse_output(output_file)
            result = self._fix_output_order(result)
            result = self._alias_non_staggered(result)
            return {k: v for k, v in result.items() if k in self._requested_record}
        finally:
            if cleanup:
                try:
                    shutil.rmtree(data_dir)
                except OSError as exc:
                    warnings.warn(f"Could not clean up temp directory {data_dir!r}: {exc}", RuntimeWarning, stacklevel=2)

    _FULL_GRID_SUFFIXES = ("_final", "_max", "_min", "_rms", "_max_all", "_min_all", "_rms_all")
    # Fields the C++ binary samples at the sensor points on every recorded time step.
    _TIME_SERIES_FIELDS = ("p", *_RENAME, *_RENAME.values())
    # Fields the C++ binary aggregates over time at the sensor points (one value per point).
    _SENSOR_AGGREGATE_SUFFIXES = ("_max", "_min", "_rms")

    def _fix_output_order(self, result):
        """Convert C++ output from F-order to C-order.

        The C++ binary writes arrays in Fortran order.  HDF5/h5py reads them
        with reversed dimensions.  We fix full-grid fields via transpose and
        reorder sensor rows from F-indexed to C-indexed.

        Expects the layout produced by :meth:`_parse_output`: time-series as
        ``(n_sensor, Nt)`` and per-sensor aggregates as ``(n_sensor,)``.
        """
        ndim = self.ndim
        grid_shape = tuple(int(n) for n in self.kgrid.N)

        # 1. Transpose full-grid fields from reversed F-order to C-order
        for key, val in result.items():
            if not isinstance(val, np.ndarray):
                continue
            is_grid = any(key.endswith(s) for s in self._FULL_GRID_SUFFIXES)
            if is_grid and val.ndim == ndim:
                result[key] = val.transpose(tuple(range(ndim - 1, -1, -1)))

        # 2. Reorder sensor points (axis 0) from F-indexed to C-indexed.
        #    Fields are selected by name, never by comparing array sizes:
        #    n_sensor may be smaller than, equal to, or larger than Nt.
        if self.sensor is None or self.sensor.mask is None:
            mask = np.ones(grid_shape, dtype=bool)
        else:
            mask = np.asarray(self.sensor.mask, dtype=bool).reshape(grid_shape)

        n_sensor = int(mask.sum())
        if n_sensor > 0 and ndim >= 2:
            f_nz = np.where(mask.ravel(order="F"))[0]
            c_nz = np.where(mask.ravel())[0]
            f_equiv = np.ravel_multi_index(np.unravel_index(c_nz, grid_shape), grid_shape, order="F")
            perm = np.searchsorted(f_nz, f_equiv)

            for key, val in result.items():
                if not isinstance(val, np.ndarray):
                    continue
                is_time_series = key in self._TIME_SERIES_FIELDS and val.ndim == 2
                # ndim >= 2 here, so a 1-D "_max"/"_min"/"_rms" field is per-sensor, not full-grid
                is_sensor_aggregate = key.endswith(self._SENSOR_AGGREGATE_SUFFIXES) and val.ndim == 1
                if is_time_series or is_sensor_aggregate:
                    if val.shape[0] != n_sensor:
                        raise ValueError(f"C++ output {key!r} has {val.shape[0]} sensor points, expected {n_sensor} from the sensor mask.")
                    result[key] = val[perm]

        return result

    def _alias_non_staggered(self, result):
        """Expose MATLAB/Python ``u*_non_staggered`` keys when those aliases were requested."""
        record = getattr(self.sensor, "record", None) or []
        record = {record} if isinstance(record, str) else set(record)
        axes = "xyz"[: self.ndim]
        wanted = {f"u{a}_non_staggered" for a in axes if "u_non_staggered" in record or f"u{a}_non_staggered" in record}
        for key in wanted:
            src = key[: -len("_non_staggered")]
            if src in result:
                result[key] = result[src]
                if src not in record and "u" not in record:
                    del result[src]
        return result

    # -- HDF5 serialization --

    def _write_hdf5(self, filepath):
        """Write all variables to HDF5 input file.

        TODO: write_matrix() opens/closes the HDF5 file on each call (~30
        calls per serialization). Batching writes into a single open/close
        would improve performance, but requires changing the shared utility.
        """
        kgrid = self.kgrid
        medium = self.medium
        source = self.source
        sensor = self.sensor
        ndim = self.ndim

        # Grid dimensions
        Nx, Ny, Nz = int(kgrid.N[0]), 1, 1
        if ndim >= 2:
            Ny = int(kgrid.N[1])
        if ndim >= 3:
            Nz = int(kgrid.N[2])

        dx = float(kgrid.spacing[0])
        dy = float(kgrid.spacing[1]) if ndim >= 2 else 0.0
        dz = float(kgrid.spacing[2]) if ndim >= 3 else 0.0
        dt = float(kgrid.dt)
        Nt = int(kgrid.Nt)

        pml_x_size = int(self.pml_size[0])
        pml_y_size = int(self.pml_size[1]) if ndim >= 2 else 0
        pml_z_size = int(self.pml_size[2]) if ndim >= 3 else 0
        pml_x_alpha = float(self.pml_alpha[0])
        pml_y_alpha = float(self.pml_alpha[1]) if ndim >= 2 else 0.0
        pml_z_alpha = float(self.pml_alpha[2]) if ndim >= 3 else 0.0

        # Sound speed and density
        c0 = np.atleast_1d(np.asarray(medium.sound_speed, dtype=np.float32))
        rho0 = np.atleast_1d(np.asarray(medium.density if medium.density is not None else 1000.0, dtype=np.float32))
        c_ref = float(np.max(c0))

        # Staggered grid density (one per active axis)
        if rho0.size == 1 or not self.use_sg:
            rho0_sg = [rho0] * ndim
        else:
            rho0_sg = self._compute_staggered_density(rho0)

        # Source flags
        has_p0 = source.p0 is not None and np.any(source.p0 != 0)
        has_p = source.p is not None and np.any(np.asarray(source.p) != 0)
        has_ux = source.ux is not None
        has_uy = source.uy is not None if ndim >= 2 else False
        has_uz = source.uz is not None if ndim >= 3 else False

        # Sensor mask index (1-based, Fortran order)
        if ndim == 2:
            grid_shape = (Nx, Ny)
        elif ndim == 3:
            grid_shape = (Nx, Ny, Nz)
        else:
            grid_shape = (Nx,)

        if sensor is None or sensor.mask is None:
            sensor_mask_index = np.arange(1, int(np.prod(grid_shape)) + 1, dtype=np.uint64)
        else:
            mask_arr = np.asarray(sensor.mask)
            if mask_arr.ndim == 2 and mask_arr.shape[0] == ndim:
                raise ValueError(
                    "Cartesian sensor masks are not supported by the cpp backend. "
                    "Use a binary (grid-shaped) mask or switch to backend='python'."
                )
            sensor_mask = mask_arr.astype(bool).reshape(grid_shape)
            sensor_mask_index = np.where(sensor_mask.flatten(order="F") != 0)[0] + 1
            sensor_mask_index = sensor_mask_index.astype(np.uint64)

        # -- Write integer variables --
        ints = {
            "Nx": Nx,
            "Ny": Ny,
            "Nz": Nz if ndim >= 3 else 1,
            "Nt": Nt,
            "pml_x_size": pml_x_size,
            "pml_y_size": pml_y_size,
            "pml_z_size": pml_z_size,
            # NOTE: Despite the name "*_source_flag", the C++ binary expects
            # the number of time points in the source signal (not a boolean).
            # 0 = no source, >0 = number of time steps in the source signal.
            "p_source_flag": np.asarray(source.p).shape[-1] if has_p else 0,
            "p0_source_flag": int(has_p0),
            "ux_source_flag": np.asarray(source.ux).shape[-1] if has_ux else 0,
            "uy_source_flag": np.asarray(source.uy).shape[-1] if has_uy else 0,
            "uz_source_flag": np.asarray(source.uz).shape[-1] if has_uz else 0,
            "sxx_source_flag": 0,
            "syy_source_flag": 0,
            "szz_source_flag": 0,
            "sxy_source_flag": 0,
            "sxz_source_flag": 0,
            "syz_source_flag": 0,
            "transducer_source_flag": 0,
            "nonuniform_grid_flag": 0,
            "nonlinear_flag": int(medium.BonA is not None and np.any(np.asarray(medium.BonA) != 0)),
            "absorbing_flag": self._get_absorbing_flag(),
            "elastic_flag": 0,
            "axisymmetric_flag": 0,
            "sensor_mask_type": 0,
        }

        for name, val in ints.items():
            write_matrix(filepath, np.array(val, dtype=np.uint64), name)

        # Sensor mask index
        write_matrix(filepath, sensor_mask_index.reshape(-1, 1).astype(np.uint64), "sensor_mask_index")

        # -- Write float variables --
        floats = {"dx": dx, "dt": dt, "c0": c0, "c_ref": c_ref, "rho0": rho0}
        if ndim >= 2:
            floats["dy"] = dy
            floats["pml_y_alpha"] = pml_y_alpha
        if ndim >= 3:
            floats["dz"] = dz
            floats["pml_z_alpha"] = pml_z_alpha
        floats["pml_x_alpha"] = pml_x_alpha
        for i, name in enumerate(["rho0_sgx", "rho0_sgy", "rho0_sgz"][:ndim]):
            floats[name] = rho0_sg[i]

        # Medium properties
        if medium.BonA is not None and np.any(np.asarray(medium.BonA) != 0):
            floats["BonA"] = np.asarray(medium.BonA, dtype=np.float32)
        if medium.alpha_coeff is not None:
            floats["alpha_coeff"] = np.asarray(medium.alpha_coeff, dtype=np.float32)
        if medium.alpha_power is not None:
            floats["alpha_power"] = np.float32(medium.alpha_power)

        # Write real-valued floats
        for name, val in floats.items():
            write_matrix(filepath, np.atleast_1d(np.asarray(val, dtype=np.float32)), name)

        # Source data
        if has_p0:
            write_matrix(filepath, np.asarray(source.p0, dtype=np.float32), "p0_source_input")
        if has_p:
            p_mask_arr = np.asarray(source.p_mask)
            if p_mask_arr.ndim == 2 and p_mask_arr.shape[0] == ndim:
                raise ValueError(
                    "Cartesian source masks (p_mask) are not supported by the cpp backend. "
                    "Use a binary (grid-shaped) mask or switch to backend='python'."
                )
            p_mask_idx = np.where(p_mask_arr.reshape(grid_shape).flatten(order="F") != 0)[0] + 1
            p_mode = getattr(source, "p_mode", None) or "additive"
            # The binary expects pre-scaled sources: pressure is converted to density
            # (1/c0^2) and split across the ndim density components (1/ndim); mass
            # sources are additionally scaled by 2*dt*c0/dx for the time step.
            if p_mode == "dirichlet":
                p_scale = 1.0 / (ndim * self._source_sound_speed(p_mask_idx) ** 2)
            else:
                p_scale = 2.0 * dt / (ndim * self._source_sound_speed(p_mask_idx) * dx)
            p_data = self._scale_source_signal(source.p, p_scale, self._c_to_f_source_order(p_mask_arr, grid_shape))
            write_matrix(filepath, p_data, "p_source_input")
            write_matrix(filepath, p_mask_idx.astype(np.uint64).reshape(-1, 1), "p_source_index")
            write_matrix(filepath, np.array(_SOURCE_MODE_MAP.get(p_mode, 2), dtype=np.uint64), "p_source_mode")
            write_matrix(filepath, np.array(int(p_data.shape[0] > 1), dtype=np.uint64), "p_source_many")

        if has_ux or has_uy or has_uz:
            u_mask_arr = np.asarray(source.u_mask)
            if u_mask_arr.ndim == 2 and u_mask_arr.shape[0] == ndim:
                raise ValueError(
                    "Cartesian source masks (u_mask) are not supported by the cpp backend. "
                    "Use a binary (grid-shaped) mask or switch to backend='python'."
                )
            u_mask_idx = np.where(u_mask_arr.reshape(grid_shape).flatten(order="F") != 0)[0] + 1
            u_mode = getattr(source, "u_mode", None) or "additive"
            # The binary expects pre-scaled sources: force sources are scaled by
            # 2*c0*dt/d_i (per-axis spacing); dirichlet sources are written as-is.
            u_c0 = self._source_sound_speed(u_mask_idx)
            u_order = self._c_to_f_source_order(u_mask_arr, grid_shape)
            u_data = {}
            for vel, flag, d_i in [("ux", has_ux, dx), ("uy", has_uy, dy), ("uz", has_uz, dz)]:
                if flag:
                    u_scale = 1.0 if u_mode == "dirichlet" else 2.0 * u_c0 * dt / d_i
                    u_data[vel] = self._scale_source_signal(getattr(source, vel), u_scale, u_order)
            # the binary has one u_source_many for all components, so they share a row count
            n_rows = max(map(len, u_data.values()))
            for vel, vel_data in u_data.items():
                write_matrix(filepath, np.broadcast_to(vel_data, (n_rows, vel_data.shape[1])), f"{vel}_source_input")
            write_matrix(filepath, u_mask_idx.astype(np.uint64).reshape(-1, 1), "u_source_index")
            write_matrix(filepath, np.array(_SOURCE_MODE_MAP.get(u_mode, 2), dtype=np.uint64), "u_source_mode")
            write_matrix(filepath, np.array(int(n_rows > 1), dtype=np.uint64), "u_source_many")

        # File attributes
        write_attributes(filepath)

    def _source_sound_speed(self, mask_idx):
        """Sound speed at the source points (1-based F-order indices, as written to the file).

        Returns a scalar when the sound speed is the same at every source point,
        otherwise one value per source point.
        """
        c0 = np.asarray(self.medium.sound_speed, dtype=np.float64)
        if c0.size == 1:
            return float(c0.flat[0])
        c0_src = c0.flatten(order="F")[np.asarray(mask_idx) - 1]
        if c0_src.size and np.all(c0_src == c0_src[0]):
            return float(c0_src[0])
        return c0_src

    @staticmethod
    def _c_to_f_source_order(mask, grid_shape):
        """Row permutation taking per-point source signals from C-order to F-order.

        ``source.p`` / ``source.u*`` hold one row per source point in the C-order
        (row-major) of the mask's nonzero points, as the Python backend applies
        them.  The binary pairs row k with entry k of ``*_source_index``, which
        is in F-order, so ``signal[perm]`` is what must be written.
        """
        points = np.argwhere(np.asarray(mask).reshape(grid_shape) != 0)
        return np.lexsort(points.T)  # last axis is the primary key -> F-order

    @staticmethod
    def _scale_source_signal(signal, scale, order=None):
        """Scale a time-varying source signal (n_series, Nt) to the units the binary expects.

        ``scale`` is a scalar or one value per source point (in the F-order of
        the source index).  With a per-point scale, a single time series shared
        by all source points is expanded to one (individually scaled) series per
        point.  ``order`` (see ``_c_to_f_source_order``) reorders one-row-per-point
        signals to the F-order of the source index before scaling.
        """
        signal = np.atleast_2d(np.asarray(signal, dtype=np.float64))
        signal = signal.reshape(-1, signal.shape[-1])
        if order is not None and signal.shape[0] > 1 and signal.shape[0] == len(order):
            signal = signal[order]
        if np.ndim(scale) > 0:
            scale = np.asarray(scale, dtype=np.float64)[:, None]
        return (signal * scale).astype(np.float32)

    def _compute_staggered_density(self, rho0):
        """Compute staggered grid density by averaging neighbors.

        Returns a list of ndim staggered density arrays (one per active axis).

        TODO: This uses np.roll (spatial averaging) which matches the legacy
        save_to_disk_func behavior. The C++ binary computes its own spectral
        interpolation internally, so this is only used as the initial estimate.
        For full physical accuracy with heterogeneous density, consider using
        spectral interpolation (FFT-based shift) instead.

        On the last plane along each axis there is no neighbour at +1/2, so
        rho0 is kept there (as in MATLAB k-Wave) instead of wrapping around to
        the first plane.
        """
        staggered = []
        for axis in range(self.ndim):
            rho0_sg = 0.5 * (rho0 + np.roll(rho0, -1, axis=axis))
            last = [slice(None)] * rho0.ndim
            last[axis] = -1
            rho0_sg[tuple(last)] = rho0[tuple(last)]
            staggered.append(rho0_sg)
        return staggered

    def _get_absorbing_flag(self):
        """Determine absorption type: 0=lossless, 1=power-law, 2=stokes."""
        medium = self.medium
        if medium.alpha_coeff is None or np.all(np.asarray(medium.alpha_coeff) == 0):
            return 0
        if medium.alpha_power is not None and abs(float(np.asarray(medium.alpha_power).flat[0]) - 2.0) < 1e-10:
            return 2  # Stokes
        return 1  # Power-law

    @staticmethod
    def _resolve_binary_path(device: str, binary_path: str | None = None) -> Path:
        """Resolve the path to the C++ k-Wave binary.

        When *binary_path* is provided the caller's custom binary is used and
        verified to exist.  Otherwise the bundled binary is selected based on
        *device* (``"gpu"`` → CUDA, or MLX on macOS; anything else → OMP) and
        verified to exist.

        Args:
            device: ``"cpu"`` or ``"gpu"``.
            binary_path: Optional path to a custom binary.  When ``None`` the
                bundled binary that ships with ``k-wave-data`` is used.

        Returns:
            Resolved :class:`~pathlib.Path` pointing at the binary.

        Raises:
            FileNotFoundError: When the binary does not exist at the resolved
                path.
            ValueError: When ``device="gpu"`` is requested on macOS and the MLX
                binary is not available (e.g. on an Intel Mac).
        """
        if binary_path is not None:
            resolved = Path(binary_path)
            if not resolved.exists():
                raise FileNotFoundError(f"Custom C++ binary not found at {resolved}.")
            return resolved

        import kwave

        if device == "gpu":
            # macOS has no CUDA: use the MLX binary, which runs on the Apple Silicon GPU (Metal)
            binary_name = "kspaceFirstOrder-MLX" if kwave.PLATFORM == "darwin" else "kspaceFirstOrder-CUDA"
        else:
            binary_name = "kspaceFirstOrder-OMP"
        resolved = kwave.BINARY_PATH / binary_name
        if not resolved.exists():
            if kwave.PLATFORM == "darwin" and device == "gpu":
                raise ValueError(
                    f"GPU binary {binary_name} not found at {resolved}. GPU simulations on macOS require Apple Silicon "
                    "and the MLX binary from the k-wave-python binary release. Use device='cpu' otherwise."
                )
            raise FileNotFoundError(f"C++ binary not found at {resolved}. Install with: pip install k-wave-data")
        return resolved

    @staticmethod
    def _warn_if_unsupported_gpu() -> None:
        """Emit a RuntimeWarning when the host GPU is below the supported compute capability.

        Silent when ``nvidia-smi`` is unavailable (None) — the binary may still
        work via PTX JIT or the user may have a custom CUDA setup.
        """
        cc = get_min_compute_capability()
        if cc is None:
            return
        if cc >= _MIN_SUPPORTED_COMPUTE_CAPABILITY:
            return

        major, minor = cc
        min_major, min_minor = _MIN_SUPPORTED_COMPUTE_CAPABILITY
        warnings.warn(
            f"k-wave-python's CUDA binary requires compute capability >= {min_major}.{min_minor} (Turing or newer). "
            f"Detected GPU has compute capability {major}.{minor}, which is not supported. "
            f"CUDA Toolkit 13.0 removed Maxwell, Pascal, and Volta support. Either:\n"
            f"  - Use backend='python' instead (NumPy/CuPy works on every CUDA-capable GPU), or\n"
            f"  - Build the C++ backend from source with CUDA Toolkit 12.x.\n"
            f"The simulation will continue but will likely fail with 'no kernel image is available for execution on the device'.",
            RuntimeWarning,
            stacklevel=user_warning_stacklevel(),
        )

    def _execute(self, input_file, output_file, *, device, num_threads, device_num, quiet, debug, binary_path=None):
        """Run the C++ k-Wave binary."""
        resolved = self._resolve_binary_path(device, binary_path)
        resolved.chmod(resolved.stat().st_mode | stat.S_IEXEC)

        if device == "gpu" and not resolved.name.startswith("kspaceFirstOrder-MLX"):
            self._warn_if_unsupported_gpu()

        # Build command-line options
        options = ["-i", input_file, "-o", output_file, *self.flags]
        if num_threads is not None:
            options.extend(["-t", str(num_threads)])
        if device_num is not None:
            options.extend(["-g", str(device_num)])

        # Verbosity: quiet=0, default=1, debug=2
        if quiet:
            options.extend(["--verbose", "0"])
        elif debug:
            options.extend(["--verbose", "2"])

        command = [str(resolved)] + options
        try:
            subprocess.run(command, capture_output=quiet, text=True, check=True)
        except subprocess.CalledProcessError as e:
            if quiet and e.stderr:
                # Surface binary error output even in quiet mode
                raise subprocess.CalledProcessError(e.returncode, e.cmd, e.stdout, e.stderr) from e
            raise

    @classmethod
    def _parse_output(cls, output_file):
        """Parse HDF5 output file into result dict.

        Sensor fields are oriented from the known on-disk layout rather than
        guessed from array sizes.  For an index sensor mask the C++ binary
        writes (as seen by h5py) time-series as ``(1, Nt_recorded, n_sensor)``
        and per-sensor aggregates as ``(1, 1, n_sensor)``; these are returned
        as ``(n_sensor, Nt_recorded)`` and ``(n_sensor,)``.  Singleton axes
        are kept, so one sensor point or one time step stays 2-D.  Everything
        else is squeezed.
        """
        import h5py

        result = {}
        with h5py.File(output_file, "r") as f:
            for key in f.keys():
                data, name = f[f"/{key}"][:], _RENAME.get(key, key)
                if data.ndim == 3 and data.shape[0] == 1 and key in cls._TIME_SERIES_FIELDS:
                    result[name] = np.ascontiguousarray(data[0].T)
                elif data.ndim == 3 and data.shape[:2] == (1, 1) and key.endswith(cls._SENSOR_AGGREGATE_SUFFIXES):
                    result[name] = data.reshape(-1)
                else:
                    result[name] = data.squeeze()
        return result
