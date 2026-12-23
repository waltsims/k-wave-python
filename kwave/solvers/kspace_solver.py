"""
Minimal N-D k-Wave Python Backend.
Supports 1D, 2D, and 3D k-space pseudospectral wave propagation.

Design: Simulation class with setup/step separation for debuggability.
"""
import warnings
from types import SimpleNamespace

import numpy as np
from tqdm import tqdm

from kwave.utils.cuda import user_warning_stacklevel

try:
    import cupy as cp
except ImportError:
    cp = None

# =============================================================================
# Utility Functions
# =============================================================================


# Zero arrays/scalars from MATLAB indicate "disabled" features
def _is_enabled(x):
    return x is not None and not (np.all(x == 0) if hasattr(x, "__len__") else x == 0)


def _noop_source(t, field):
    return field


def _to_cpu(x):
    return x.get() if hasattr(x, "get") else x


def _array_sum(arrays):
    """Sum arrays, preserving dtype.

    ``sum(arrays)`` starts from Python ``int 0``; under numpy < 2 (NEP 50)
    that promotes float32 inputs to float64.  Starting from ``arrays[0]``
    keeps the result's dtype equal to the elements'.
    """
    out = arrays[0]
    for a in arrays[1:]:
        out = out + a
    return out


_U_NON_STAGGERED_ALIASES = frozenset({"u_non_staggered", "ux_non_staggered", "uy_non_staggered", "uz_non_staggered"})


def _warn_u_non_staggered_aliases(record):
    if _U_NON_STAGGERED_ALIASES.intersection(record):
        warnings.warn(
            "sensor.record fields u_non_staggered / ux_non_staggered / uy_non_staggered / uz_non_staggered "
            'are deprecated aliases; use "u" / "ux" / "uy" / "uz" instead (removed in v1.0.0).',
            DeprecationWarning,
            stacklevel=user_warning_stacklevel(),
        )


def _expand_to_grid(val, grid_shape, xp, name="parameter", dtype=float):
    if val is None:
        raise ValueError(f"Missing required parameter: {name}")
    arr = xp.array(val, dtype=dtype).ravel()
    grid_size = int(np.prod(grid_shape))
    if arr.size == 1:
        return xp.full(grid_shape, arr[0], dtype=dtype)
    if arr.size == grid_size:
        return arr.reshape(grid_shape)
    raise ValueError(f"{name} size {arr.size} incompatible with grid size {grid_size}")


def _build_source_op(mask_raw, signal_raw, mode, scale, *, xp, grid_shape, grid_size, source_kappa, diff_fn, dtype=float):
    """Build a source injection operator for one field variable.

    Returns a callable (t, field) → field that injects scaled source values.
    ``dtype`` controls the precision of the source signal buffer (matches the
    field precision set by ``data_cast``).
    """
    mask = xp.array(mask_raw, dtype=bool).ravel()
    if mask.size == 1:
        mask = xp.full(grid_shape, bool(mask[0]), dtype=bool).ravel()
    n_src = int(xp.sum(mask))

    signal_arr = xp.array(signal_raw, dtype=dtype)
    if signal_arr.ndim == 1:
        signal = signal_arr.reshape(1, -1)
    else:
        signal = signal_arr.reshape(-1, signal_arr.shape[-1]) if signal_arr.ndim > 2 else signal_arr

    scaled = signal * xp.atleast_1d(xp.asarray(scale, dtype=dtype))[:, None]
    signal_len = scaled.shape[1]

    def get_val(t):
        if scaled.shape[0] == 1:
            return xp.full(n_src, scaled[0, t], dtype=dtype)
        return scaled[:, t]

    def dirichlet(t, field):
        if t >= signal_len:
            return field
        flat = field.flatten()  # copy — mutation is intentional
        flat[mask] = get_val(t)
        return flat.reshape(grid_shape)

    # Pre-allocate buffer to avoid per-step allocation
    _src_buf = xp.zeros(grid_size, dtype=dtype)

    def additive_kspace(t, field):
        if t >= signal_len:
            return field
        _src_buf[:] = 0
        _src_buf[mask] = get_val(t)
        src = _src_buf.reshape(grid_shape)
        return field + diff_fn(src, source_kappa)

    def additive_no_correction(t, field):
        if t >= signal_len:
            return field
        _src_buf[:] = 0
        _src_buf[mask] = get_val(t)
        return field + _src_buf.reshape(grid_shape)

    ops = {"dirichlet": dirichlet, "additive": additive_kspace, "additive-no-correction": additive_no_correction}
    if mode not in ops:
        raise ValueError(f"Unknown source mode: {mode!r}. Use 'additive', 'additive-no-correction', or 'dirichlet'.")
    return ops[mode]


# =============================================================================
# Simulation Class
# =============================================================================


class Simulation:
    """N-D k-Space Pseudospectral Wave Propagator with setup/step separation.

    Usage:
        sim = Simulation(kgrid, medium, source, sensor)
        sim.setup()                    # Inspect sim.p, sim.op_grad_list, etc.
        sim.step()                     # One time step, inspect fields
        results = sim.run()            # Run remaining steps, return results

    Or simply:
        results = Simulation(kgrid, medium, source, sensor).run()
    """

    def __init__(
        self,
        kgrid,
        medium,
        source,
        sensor,
        *,
        device="cpu",
        use_sg=True,
        use_kspace=True,
        smooth_p0=True,
        pml_size=None,
        pml_alpha=None,
        pml_inside=False,
        quiet=False,
        dtype=None,
    ):
        self.kgrid = kgrid
        self.medium = medium
        self.source = source
        self.sensor = sensor
        self.use_sg = use_sg
        self.use_kspace = use_kspace
        self.smooth_p0 = smooth_p0
        self.quiet = quiet
        self._pml_size_override = pml_size
        self._pml_alpha_override = pml_alpha
        # True: the PML is part of the caller's grid, so ``*_final`` fields are returned over the full grid.
        # False: the caller padded the grid for the PML, so ``*_final`` fields are cropped to the interior.
        self.pml_inside = pml_inside
        # Compute precision for state arrays. ``None`` defaults to float64 (matches
        # MATLAB k-Wave). Only float32 / float64 are validated by the solver.
        if dtype is None:
            self._dtype = np.float64
        elif dtype in (np.float32, np.float64):
            self._dtype = dtype
        else:
            try:
                resolved = np.dtype(dtype).type
            except TypeError as e:
                raise ValueError(f"dtype must be np.float32 or np.float64 (or string equivalent), got {dtype!r}") from e
            if resolved not in (np.float32, np.float64):
                raise ValueError(f"dtype must resolve to float32 or float64, got {resolved.__name__}")
            self._dtype = resolved
        # Companion complex dtype for FFT outputs.  numpy<2 (np.fft) always upcasts
        # to complex128 regardless of input precision; we cast back so the rest of
        # the pipeline stays in self._dtype.  Harmless on numpy 2+ and on cupy
        # (which already respects input precision).
        self._complex_dtype = np.complex64 if self._dtype is np.float32 else np.complex128
        # kWaveGrid doesn't have pml_size_x attrs; warn if PML will silently be disabled
        if pml_size is None:
            from kwave.kgrid import kWaveGrid as _KWG

            if isinstance(kgrid, _KWG):
                import warnings

                warnings.warn(
                    "Simulation received a kWaveGrid without explicit pml_size; "
                    "PML will be disabled. Pass pml_size=(20,)*kgrid.dim or use "
                    "kspaceFirstOrder() which handles PML automatically.",
                    UserWarning,
                    stacklevel=2,
                )
        if device == "gpu":
            if cp is None:
                raise ImportError("CuPy is required for GPU backend but is not installed. Install with: pip install cupy-cuda12x")
            self.xp = cp
        elif device == "cpu":
            self.xp = np
        else:
            raise ValueError(f"Unknown device {device!r}. Use 'gpu' or 'cpu'.")
        self._is_setup = False
        self.t = 0  # Current time step

    def setup(self):
        """Initialize operators and fields. Call before step()/run()."""
        xp = self.xp

        # Support both kWaveGrid (.N, .spacing, .dim) and SimpleNamespace (Nx/dx — MATLAB interop)
        if hasattr(self.kgrid, "N") and hasattr(self.kgrid, "spacing"):
            self.grid_shape = tuple(int(n) for n in self.kgrid.N)
            self.spacing = [float(d) for d in self.kgrid.spacing]
        else:
            grid_dims, self.spacing = [], []
            for axis in ["x", "y", "z"]:
                N = getattr(self.kgrid, f"N{axis}", None)
                d = getattr(self.kgrid, f"d{axis}", None)
                if N is not None and d is not None:
                    grid_dims.append(int(N))
                    self.spacing.append(float(d))
                else:
                    break
            self.grid_shape = tuple(grid_dims)
        self.ndim = len(self.grid_shape)
        self.Nt = int(self.kgrid.Nt)
        self.dt = float(self.kgrid.dt)

        self.c0 = _expand_to_grid(self.medium.sound_speed, self.grid_shape, xp, "sound_speed", dtype=self._dtype)
        density = getattr(self.medium, "density", None)
        self.rho0 = _expand_to_grid(density if density is not None else 1000.0, self.grid_shape, xp, "density", dtype=self._dtype)
        self.c_ref = float(xp.max(self.c0))

        self._setup_sensor_mask()
        self._setup_pml()
        self._setup_kspace_operators()
        self._setup_physics_operators()
        self._setup_source_operators()
        self._setup_fields()

        self._is_setup = True
        return self

    def _setup_sensor_mask(self):
        """Build self._extract(field) → sensor values."""
        xp = self.xp

        mask_raw = getattr(self.sensor, "mask", None)
        grid_numel = int(np.prod(self.grid_shape))

        def _is_binary(arr):
            """numel matches grid → boolean mask (matches MATLAB isCartesian logic)."""
            if arr.ndim == 2 and arr.shape[0] == self.ndim:
                return False  # defer to _is_cartesian
            return arr.size == 1 or arr.size == grid_numel

        def _is_cartesian(arr):
            """First dimension matches ndim, remaining are query points."""
            return arr.ndim == 2 and arr.shape[0] == self.ndim

        if mask_raw is None:
            self.n_sensor_points = grid_numel
            self._extract = lambda f: f.ravel()
        else:
            mask_arr = np.asarray(mask_raw, dtype=float)
            # Check Cartesian first to avoid ambiguity when size == grid_numel
            if _is_cartesian(mask_arr):
                self._setup_cartesian_extract(mask_arr)
            elif _is_binary(mask_arr):
                bmask = xp.array(mask_arr, dtype=bool).ravel()
                if bmask.size == 1:
                    bmask = xp.full(grid_numel, bool(bmask[0]), dtype=bool)
                self.n_sensor_points = int(xp.sum(bmask))
                idx = xp.where(bmask)[0]
                self._extract = lambda f, _i=idx: f.ravel()[_i]
            else:
                raise ValueError(
                    f"Sensor mask shape {mask_arr.shape} is neither binary " f"(numel={grid_numel}) nor Cartesian ({self.ndim}, N_points)"
                )

        # Parse sensor.record (default matches MATLAB: pressure time-series + final snapshot)
        record = getattr(self.sensor, "record", None) or ("p", "p_final")
        if isinstance(record, str):
            record = (record,)
        _warn_u_non_staggered_aliases(record)
        self.record = set(record)
        if "u" in self.record:
            self.record.discard("u")
            self.record.update(f"u{a}" for a in "xyz"[: self.ndim])
        if "u_staggered" in self.record:
            self.record.discard("u_staggered")
            self.record.update(f"u{a}_staggered" for a in "xyz"[: self.ndim])

        # Expand shorthand velocity keys: u_max → ux_max, uy_max, uz_max
        # ("u_non_staggered" is MATLAB's name for what this solver records as "ux", "uy", "uz")
        for suffix in ("_max", "_min", "_rms", "_final", "_non_staggered"):
            if f"u{suffix}" in self.record:
                self.record.discard(f"u{suffix}")
                self.record.update(f"u{a}{suffix}" for a in "xyz"[: self.ndim])

        # Expand intensity shorthands
        if "I" in self.record or "I_avg" in self.record:
            if "I" in self.record:
                self.record.discard("I")
                self.record.update(f"I{a}" for a in "xyz"[: self.ndim])
            if "I_avg" in self.record:
                self.record.discard("I_avg")
                self.record.update(f"I{a}_avg" for a in "xyz"[: self.ndim])

        # Reject fields the solver would otherwise silently drop (e.g. "u_split_field", "p_max_all")
        axes = "xyz"[: self.ndim]
        supported = {"p", "p_max", "p_min", "p_rms", "p_final"}
        supported.update(f"u{a}{s}" for a in axes for s in ("", "_staggered", "_non_staggered", "_max", "_min", "_rms", "_final"))
        supported.update(f"I{a}{s}" for a in axes for s in ("", "_avg"))
        unsupported = sorted(str(k) for k in self.record - supported)
        if unsupported:
            shorthands = {"u", "u_staggered", "u_non_staggered", "u_max", "u_min", "u_rms", "u_final", "I", "I_avg"}
            raise ValueError(
                f"Unsupported sensor.record field(s) for the Python backend ({self.ndim}D): {unsupported}. "
                f"Supported fields: {sorted(supported | shorthands)}"
            )

        # Snapshot of what the user actually requested (after shorthand expansion)
        self._requested_record = set(self.record)

        # Add internal dependencies: aggregates and the non-staggered alias need base time-series, intensity needs p + u
        for key in list(self.record):
            for suffix in ("_max", "_min", "_rms", "_non_staggered"):
                if key.endswith(suffix):
                    self.record.add(key[: -len(suffix)])
        if any(k.startswith("I") for k in self._requested_record):
            self.record.update(["p"] + [f"u{a}" for a in "xyz"[: self.ndim]])

        # sensor.record_start_index uses MATLAB 1-based convention (1 = first step)
        raw = getattr(self.sensor, "record_start_index", None)
        record_start_raw = int(raw) if raw is not None else 1
        if record_start_raw < 1:
            raise ValueError(f"sensor.record_start_index must be >= 1 (1-based, MATLAB convention), got {record_start_raw}")
        if record_start_raw > self.Nt:
            raise ValueError(f"sensor.record_start_index ({record_start_raw}) exceeds Nt ({self.Nt})")
        self.record_start_index = record_start_raw - 1
        self.num_recorded_time_points = self.Nt - self.record_start_index

    def _setup_cartesian_extract(self, cart_pos):
        """Build self._extract using regular-grid interpolation.

        Uses ``scipy.interpolate.RegularGridInterpolator`` for piecewise-linear
        interpolation on the structured grid.  Setup is O(1) in grid size and
        each extraction is O(n_sensor).
        """
        from scipy.interpolate import RegularGridInterpolator

        xp = self.xp
        cart = cart_pos  # (ndim, n_pts) — guaranteed by caller
        self.n_sensor_points = cart.shape[1]

        axis_coords = [(np.arange(N) - N // 2) * d for N, d in zip(self.grid_shape, self.spacing)]

        if self.ndim == 1:
            x_vec, cart_x = axis_coords[0], cart.flatten()

            def _extract_1d(f):
                return xp.asarray(np.interp(cart_x, x_vec, _to_cpu(f).ravel()))

            self._extract = _extract_1d
            return

        # Pre-build interpolator with a dummy field; update .values each step
        query = cart.T  # (n_pts, ndim) — fixed for the simulation
        dummy = np.zeros(tuple(len(ax) for ax in axis_coords))
        rgi = RegularGridInterpolator(axis_coords, dummy, method="linear", bounds_error=True)

        def _extract_rgi(f):
            rgi.values = _to_cpu(f)
            return xp.asarray(rgi(query))

        self._extract = _extract_rgi

    def _setup_pml(self):
        """Build Perfectly Matched Layer absorption operators for each dimension."""
        xp = self.xp
        axis_names = ["x", "y", "z"]

        # TODO: reuse kwave/utils/pml.py:get_pml instead of reimplementing (needs xp= arg for CuPy)
        self.pml_list = []  # For pressure/density
        self.pml_sg_list = []  # For velocity (staggered grid)
        self.pml_sizes = []  # PML thickness per axis (for interior slicing)

        from kwave.utils.pml import get_pml

        for axis in range(self.ndim):
            N = self.grid_shape[axis]
            dx = self.spacing[axis]
            name = axis_names[axis]

            if self._pml_size_override is not None:
                pml_size = int(self._pml_size_override[axis])
            else:
                # MATLAB interop: SimpleNamespace kgrids carry pml_size_x/y/z; kWaveGrid does not
                pml_size = int(getattr(self.kgrid, f"pml_size_{name}", 0))
            if self._pml_alpha_override is not None:
                pml_alpha = float(self._pml_alpha_override[axis])
            else:
                pml_alpha = float(getattr(self.kgrid, f"pml_alpha_{name}", 0))
            # Crop by the PML thickness even when pml_alpha == 0: callers pad the grid by pml_size regardless of absorption
            self.pml_sizes.append(pml_size)

            if pml_size == 0 or pml_alpha == 0:
                shape = [1] * self.ndim
                shape[axis] = N
                self.pml_list.append(xp.ones(shape, dtype=self._dtype))
                self.pml_sg_list.append(xp.ones(shape, dtype=self._dtype))
            else:
                # dimension=2 gives shape (1, N) which we reshape for broadcasting.
                # get_pml returns float64; cast so the per-step PML multiply doesn't
                # upcast self.p / self.u (would silently break dtype='single').
                pml = get_pml(N, dx, self.dt, self.c_ref, pml_size, pml_alpha, staggered=False, dimension=2, xp=xp)
                pml_sg = get_pml(N, dx, self.dt, self.c_ref, pml_size, pml_alpha, staggered=True, dimension=2, xp=xp)

                shape = [1] * self.ndim
                shape[axis] = N
                self.pml_list.append(pml.flatten().reshape(shape).astype(self._dtype))
                self.pml_sg_list.append(pml_sg.flatten().reshape(shape).astype(self._dtype))

    def _setup_kspace_operators(self):
        """Build k-space gradient/divergence operators for each dimension."""
        xp = self.xp
        self.k_list = []

        # First pass: build k-vectors for each dimension.
        # ``fftfreq`` returns float64 by default; cast so the k-space operators
        # (kappa, op_grad_list, op_div_list, _k_mag) match self._dtype.  Without
        # this cast, _diff's FFT round-trip with a float64 op upcasts the
        # float32 field back to float64 -- silently breaking dtype='single'.
        for axis, (N, dx) in enumerate(zip(self.grid_shape, self.spacing)):
            k = (2 * np.pi * xp.fft.fftfreq(N, d=dx)).astype(self._dtype)
            shape = [1] * self.ndim
            shape[axis] = N
            self.k_list.append(k.reshape(shape))

        k_mag_sq = self.k_list[0] ** 2
        for k in self.k_list[1:]:
            k_mag_sq = k_mag_sq + k**2
        k_mag = xp.sqrt(k_mag_sq)
        self._k_mag = k_mag  # cached for _fractional_laplacian
        if self.use_kspace:
            self.kappa = xp.sinc((self.c_ref * k_mag * self.dt / 2) / np.pi)
            self.source_kappa = xp.cos(self.c_ref * k_mag * self.dt / 2)
        else:
            self.kappa = 1
            self.source_kappa = 1

        # Per-dimension operators with kappa pre-multiplied to avoid per-step work
        # Staggered grid shifts: exp(±jk*dx/2) offsets between pressure and velocity grids
        self.op_grad_list = []
        self.op_div_list = []
        for axis, (N, dx) in enumerate(zip(self.grid_shape, self.spacing)):
            k = self.k_list[axis]
            if self.use_sg:
                self.op_grad_list.append(1j * k * xp.exp(1j * k * dx / 2) * self.kappa)
                self.op_div_list.append(1j * k * xp.exp(-1j * k * dx / 2) * self.kappa)
            else:
                self.op_grad_list.append(1j * k * self.kappa)
                self.op_div_list.append(1j * k * self.kappa)

    def _setup_physics_operators(self):
        """Initialize absorption, dispersion, and nonlinearity coefficients."""
        alpha_np, alpha_power = self._alpha_neper_and_power()
        self._init_absorption(alpha_np, alpha_power)
        self._init_dispersion(alpha_np, alpha_power)
        self._init_nonlinearity()

    def _alpha_neper_and_power(self):
        """Compute ``(alpha_np, alpha_power)`` once for both absorption and dispersion.

        Returns ``(None, None)`` when absorption is disabled (``alpha_coeff = 0``).
        Otherwise expands ``alpha_coeff`` to the grid and converts dB -> Np using
        ``db2neper``.
        """
        from kwave.utils.conversion import db2neper

        if not _is_enabled(getattr(self.medium, "alpha_coeff", 0)):
            return None, None
        alpha_power = float(self.xp.array(getattr(self.medium, "alpha_power", 1.5)).flatten()[0])
        alpha_coeff = _expand_to_grid(self.medium.alpha_coeff, self.grid_shape, self.xp, "alpha_coeff", dtype=self._dtype)
        return db2neper(alpha_coeff, alpha_power), alpha_power

    def _init_absorption(self, alpha_np, alpha_power):
        """Bind absorption coefficients and the ``step()`` dispatch lambda.

        Sets, for introspection by numerical users:

        - ``self.tau`` -- absorption coefficient on the grid, ``None`` if disabled.
          Stokes uses ``-2 alpha c0``; power-law uses ``-2 alpha c0^(y-1)``.
        - ``self.nabla1`` -- ``|k|^(y-2)`` fractional-Laplacian operator in
          k-space, or ``None`` for Stokes / disabled (no FFT round-trip).

        And binds ``self._absorption(div_u)`` for branch-free invocation in
        ``step()``.  The lambda reads from ``self.tau`` / ``self.nabla1`` so a
        post-setup tweak (``sim.tau *= 1.1``) is picked up automatically;
        toggling enabled<->disabled requires re-running setup.
        """
        alpha_mode = getattr(self.medium, "alpha_mode", None)
        if alpha_np is None or alpha_mode == "no_absorption":
            self.tau = None
            self.nabla1 = None
            self._absorption = lambda div_u: 0
        elif abs(alpha_power - 2.0) < 1e-10:  # Stokes
            self.tau = -2 * alpha_np * self.c0
            self.nabla1 = None  # no fractional Laplacian; direct multiply
            self._absorption = lambda div_u: self.tau * self.rho0 * div_u
        else:  # full power-law
            self.tau = -2 * alpha_np * self.c0 ** (alpha_power - 1)
            self.nabla1 = self._fractional_laplacian(alpha_power - 2)
            self._absorption = lambda div_u: self.tau * self._diff(self.rho0 * div_u, self.nabla1)

    def _init_dispersion(self, alpha_np, alpha_power):
        """Bind dispersion coefficients and the ``step()`` dispatch lambda.

        Sets, for introspection:

        - ``self.eta`` -- dispersion coefficient ``2 alpha c0^y * tan(pi y / 2)``
          on the grid, ``None`` if disabled.  ``tan(pi y / 2)`` is the singular
          factor that blows up as ``alpha_power -> 1`` (issue #664) -- check
          ``sim.eta`` to see the magnitude near unity.
        - ``self.nabla2`` -- ``|k|^(y-1)`` fractional-Laplacian operator, or
          ``None`` if disabled.

        Disabled when ``alpha_coeff = 0``, ``alpha_mode in {'no_absorption',
        'no_dispersion'}``, or Stokes (``alpha_power == 2``).
        """
        alpha_mode = getattr(self.medium, "alpha_mode", None)
        is_stokes = alpha_power is not None and abs(alpha_power - 2.0) < 1e-10
        if alpha_np is None or alpha_mode in ("no_absorption", "no_dispersion") or is_stokes:
            self.eta = None
            self.nabla2 = None
            self._dispersion = lambda rho: 0
        else:
            self.eta = 2 * alpha_np * self.c0**alpha_power * self.xp.tan(np.pi * alpha_power / 2)
            self.nabla2 = self._fractional_laplacian(alpha_power - 1)
            self._dispersion = lambda rho: self.eta * self._diff(rho, self.nabla2)

    def _init_nonlinearity(self):
        """Bind the nonlinearity coefficient and ``step()`` dispatch lambdas.

        Sets, for introspection:

        - ``self.BonA`` -- nonlinearity parameter B/A on the grid, ``None`` if
          disabled.

        And binds two callables for branch-free use in ``step()``:

        - ``self._nonlinearity(rho)`` -- the additive nonlinear term in the
          equation of state.
        - ``self._nl_factor(rho_split)`` -- the multiplicative factor on the
          mass-conservation update.  Lossless path returns ``1.0`` without
          summing ``rho_split``.
        """
        BonA_raw = getattr(self.medium, "BonA", 0)
        if not _is_enabled(BonA_raw):
            self.BonA = None
            self._nonlinearity = lambda rho: 0
            self._nl_factor = lambda rho_split: 1.0
        else:
            self.BonA = _expand_to_grid(BonA_raw, self.grid_shape, self.xp, "BonA", dtype=self._dtype)
            self._nonlinearity = lambda rho: self.BonA * rho**2 / (2 * self.rho0)
            self._nl_factor = lambda rho_split: (2 * _array_sum(rho_split) + self.rho0) / self.rho0

    def _setup_source_operators(self):
        """Build time-varying source injection operators.

        Source scaling follows kspaceFirstOrder_scaleSourceTerms.m.

        Pressure sources are injected as mass sources into the split density
        fields (rho_x, rho_y, ...).  Since p = c0^2 * (rho_x + rho_y + ...),
        the user-supplied pressure must be converted to density and divided
        equally across n_rho_splits = ndim components:

            dirichlet:  source.p / (n * c0^2)
            additive:   source.p * 2*dt / (n * c0 * dx)

        The 1/c0^2 converts pressure to density (equation of state).
        The 1/n splits evenly so the sum reconstructs the correct total.
        The 2*dt/(c0*dx) factor accounts for the leapfrog time discretization
        (see Cox et al., IEEE IUS 2018).

        Velocity sources use per-axis grid spacing (dx, dy, dz):

            additive:   source.ux * 2*c0*dt / dx   (and dy for uy, dz for uz)
        """
        xp = self.xp
        grid_size = int(np.prod(self.grid_shape))

        def _expand_mask(mask_raw):
            mask = xp.array(mask_raw, dtype=bool).ravel()
            if mask.size == 1:
                mask = xp.full(self.grid_shape, bool(mask[0]), dtype=bool).ravel()
            return mask

        def source_scale(mask_raw, c0):
            """Get per-source-point sound speed values."""
            mask = _expand_mask(mask_raw)
            c0_flat = c0.ravel()
            n_src = int(xp.sum(mask))
            return c0_flat[mask] if c0_flat.size > 1 else xp.full(n_src, float(c0_flat))

        def build_op(mask_raw, signal_raw, mode, scale):
            """Build a source injection operator for one field variable."""
            if not (_is_enabled(mask_raw) and _is_enabled(signal_raw)):
                return None
            return _build_source_op(
                mask_raw,
                signal_raw,
                mode,
                scale,
                xp=xp,
                grid_shape=self.grid_shape,
                grid_size=grid_size,
                source_kappa=self.source_kappa,
                diff_fn=self._diff,
                dtype=self._dtype,
            )

        # --- Pressure source ---
        p_mask = getattr(self.source, "p_mask", 0)
        p_signal = getattr(self.source, "p", 0)
        p_mode = getattr(self.source, "p_mode", None) or "additive"
        n_rho_splits = self.ndim  # pressure splits evenly across density components
        if _is_enabled(p_mask) and _is_enabled(p_signal):
            c0_src = source_scale(p_mask, self.c0)
            # kspaceFirstOrder_scaleSourceTerms: dx is used for every density split, also when dx != dy
            dirichlet = p_mode == "dirichlet"
            scale = 1.0 / (n_rho_splits * c0_src**2) if dirichlet else 2 * self.dt / (n_rho_splits * c0_src * self.spacing[0])
            self._source_p_ops = [build_op(p_mask, p_signal, p_mode, scale)] * self.ndim
        else:
            self._source_p_ops = [_noop_source] * self.ndim

        # --- Velocity sources (per-axis grid spacing) ---
        u_mask = getattr(self.source, "u_mask", 0)
        u_mode = getattr(self.source, "u_mode", None) or "additive"
        self._source_u_ops = []
        for i, vel in enumerate(["ux", "uy", "uz"][: self.ndim]):
            u_signal = getattr(self.source, vel, 0)
            di = self.spacing[i]  # dx for ux, dy for uy, dz for uz
            if _is_enabled(u_mask) and _is_enabled(u_signal):
                c0_src = source_scale(u_mask, self.c0)
                if u_mode == "dirichlet":
                    scale = xp.ones_like(c0_src)
                else:
                    # u_i += source.u_i * 2*c0*dt / d_i
                    scale = 2 * c0_src * self.dt / di
                op = build_op(u_mask, u_signal, u_mode, scale)
                self._source_u_ops.append(op)
            else:
                self._source_u_ops.append(_noop_source)

    def _setup_fields(self):
        """Initialize pressure, velocity, and density fields."""
        xp = self.xp

        self.p = xp.zeros(self.grid_shape, dtype=self._dtype)
        self.u = [xp.zeros(self.grid_shape, dtype=self._dtype) for _ in range(self.ndim)]
        # Split density per dimension enables independent PML absorption in each direction
        self.rho_split = [xp.zeros(self.grid_shape, dtype=self._dtype) for _ in range(self.ndim)]

        if self.use_sg:
            self.rho0_staggered = [self._stagger(self.rho0, axis) for axis in range(self.ndim)]
        else:
            self.rho0_staggered = [self.rho0] * self.ndim

        # Precompute fixed coefficients used every time step
        self.c0_sq = self.c0**2
        self.dt_over_rho0 = [self.dt / rho for rho in self.rho0_staggered]

        # Sensor data storage (sized based on record_start_index)
        self.sensor_data = {}
        if "p" in self.record:
            self.sensor_data["p"] = xp.zeros((self.n_sensor_points, self.num_recorded_time_points), dtype=self._dtype)
        for a in "xyz"[: self.ndim]:
            for suffix in ("", "_staggered"):
                v = f"u{a}{suffix}"
                if v in self.record:
                    self.sensor_data[v] = xp.zeros((self.n_sensor_points, self.num_recorded_time_points), dtype=self._dtype)

        # Spectral shift: move velocity from staggered (mid-cell) to collocated (pressure) grid
        self.unstagger_ops = [xp.exp(-1j * self.k_list[ax] * self.spacing[ax] / 2) for ax in range(self.ndim)]

        # Initial pressure source (p0)
        p0_raw = getattr(self.source, "p0", 0)
        if _is_enabled(p0_raw):
            p0 = _expand_to_grid(p0_raw, self.grid_shape, xp, "p0", dtype=self._dtype)
            if self.smooth_p0 and self.ndim >= 2:
                from kwave.utils.filters import smooth

                # smooth() is order-agnostic (uses FFT on shape)
                p0 = xp.asarray(smooth(_to_cpu(p0), restore_max=True), dtype=self._dtype)
            self._p0_initial = p0
        else:
            self._p0_initial = None

    def step(self):
        """Advance simulation by one time step. Returns self for chaining."""
        if not self._is_setup:
            self.setup()
        if self.t >= self.Nt:
            return self

        xp = self.xp

        # Momentum equation: du_i/dt = -grad_i(p)/rho, with PML
        # Share forward FFT of p across all gradient axes
        P = xp.fft.fftn(self.p).astype(self._complex_dtype, copy=False)
        for i in range(self.ndim):
            pml_sg = self.pml_sg_list[i]
            grad_p_i = xp.real(xp.fft.ifftn(self.op_grad_list[i] * P)).astype(self._dtype, copy=False)
            self.u[i] = pml_sg * (pml_sg * self.u[i] - self.dt_over_rho0[i] * grad_p_i)
            self.u[i] = self._source_u_ops[i](self.t, self.u[i])

        # Mass conservation: drho_i/dt = -rho0 * div_i(u_i) * nl_factor, with PML
        nl_factor = self._nl_factor(self.rho_split)
        div_u_total = xp.zeros(self.grid_shape, dtype=self._dtype)
        for i in range(self.ndim):
            pml = self.pml_list[i]
            div_u_i = self._diff(self.u[i], self.op_div_list[i])
            div_u_total += div_u_i
            self.rho_split[i] = pml * (pml * self.rho_split[i] - self.dt * self.rho0 * div_u_i * nl_factor)
            self.rho_split[i] = self._source_p_ops[i](self.t, self.rho_split[i])

        # Equation of state:  p = c0^2 * (rho + absorption - dispersion + nonlinearity)
        rho_total = _array_sum(self.rho_split)
        self.p = self.c0_sq * (
            rho_total + self._absorption(div_u_total) - self._dispersion(rho_total) + self._nonlinearity(rho_total)
        )

        # At t=0, override equation of state with p0; set u(dt/2) for leapfrog.
        # MATLAB convention (kspaceFirstOrder2D.m line 920): u(dt/2) = +dt/(2*rho) * grad(p0)
        # The positive sign is correct: we are setting u at t=+dt/2 (not t=-dt/2).
        # The constraint u(dt/2) = -u(-dt/2) forces u(t1) = 0; the value assigned here is u(dt/2).
        if self.t == 0 and self._p0_initial is not None:
            self.p = self._p0_initial.copy()
            for i in range(self.ndim):
                self.rho_split[i] = self._p0_initial / (self.c0_sq * self.ndim)
                self.u[i] = (self.dt_over_rho0[i] / 2) * self._diff(self.p, self.op_grad_list[i])

        # Record sensor data (binary: index extraction, Cartesian: RegularGridInterpolator linear)
        if self.t >= self.record_start_index:
            file_index = self.t - self.record_start_index
            if "p" in self.sensor_data:
                self.sensor_data["p"][:, file_index] = self._extract(self.p)
            for i, a in enumerate("xyz"[: self.ndim]):
                if f"u{a}" in self.sensor_data:  # non-staggered (collocated with pressure)
                    shifted = xp.real(xp.fft.ifftn(self.unstagger_ops[i] * xp.fft.fftn(self.u[i]))).astype(self._dtype, copy=False)
                    self.sensor_data[f"u{a}"][:, file_index] = self._extract(shifted)
                if f"u{a}_staggered" in self.sensor_data:  # raw staggered grid
                    self.sensor_data[f"u{a}_staggered"][:, file_index] = self._extract(self.u[i])
        self.t += 1
        return self

    def run(self):
        """Run simulation to completion. Returns results dict."""
        if not self._is_setup:
            self.setup()
        remaining = self.Nt - self.t
        if not self.quiet and remaining > 0:
            with tqdm(total=remaining, desc="k-Wave", unit="step") as pbar:
                while self.t < self.Nt:
                    self.step()
                    pbar.update(1)
        else:
            while self.t < self.Nt:
                self.step()
        # Copy to CPU one-by-one, freeing GPU memory as we go
        result = {}
        for k in list(self.sensor_data):
            result[k] = _to_cpu(self.sensor_data.pop(k))
        result.update(_compute_aggregates(result, self.ndim, self.record))
        for a in "xyz"[: self.ndim]:
            if f"u{a}_non_staggered" in self._requested_record:
                result[f"u{a}_non_staggered"] = result[f"u{a}"]
        if "p" in result and any(f"u{a}" in result for a in "xyz"):
            if any(k.startswith("I") for k in self._requested_record):
                result.update(acoustic_intensity(result))
        # Final-state snapshots at last timestep: full grid if the PML is inside the user grid, else interior (excluding PML)
        pml_crop = (0,) * self.ndim if self.pml_inside else self.pml_sizes
        interior = tuple(slice(s, N - s if s else None) for s, N in zip(pml_crop, self.grid_shape))
        if "p_final" in self._requested_record:
            result["p_final"] = _to_cpu(self.p[interior].copy())
        if any(f"u{a}_final" in self._requested_record for a in "xyz"):
            for i, a in enumerate("xyz"[: self.ndim]):
                if f"u{a}_final" in self._requested_record:
                    result[f"u{a}_final"] = _to_cpu(self.u[i][interior].copy())
        return {k: v for k, v in result.items() if k in self._requested_record}

    # Helper methods
    def _diff(self, f, op):
        """Spectral differentiation: F^-1[op * F[f]].

        For gradient/divergence ops, kappa is pre-multiplied at setup.
        For fractional Laplacian ops (absorption/dispersion), kappa is not needed.
        ``op=None`` is a true identity (returns ``f`` unchanged) and short-circuits
        the FFT round-trip.  Used by the Stokes absorption path, which historically
        applied ``-2 alpha c0 rho0 * div_u`` directly with no fractional Laplacian.
        Note this is *not* equivalent to ``op=_fractional_laplacian(0)`` -- that
        operator is ``1`` everywhere except the DC bin, which is forced to ``0``,
        so it would silently zero out the DC component of ``f``.
        """
        if op is None:
            return f
        xp = self.xp
        return xp.real(xp.fft.ifftn(op * xp.fft.fftn(f))).astype(self._dtype, copy=False)

    def _stagger(self, arr, axis):
        """Compute staggered grid values (average neighbors along axis)."""
        if arr.size == 1:
            return arr
        xp = self.xp
        lo = [slice(None)] * arr.ndim
        hi = [slice(None)] * arr.ndim
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        avg = 0.5 * (arr[tuple(lo)] + arr[tuple(hi)])
        last = [slice(None)] * arr.ndim
        last[axis] = slice(-1, None)
        return xp.concatenate([avg, arr[tuple(last)]], axis=axis)

    def _fractional_laplacian(self, power):
        """N-D fractional Laplacian |k|^power, using cached k_mag from setup."""
        xp = self.xp
        k_mag = self._k_mag
        with np.errstate(divide="ignore", invalid="ignore"):
            return xp.where(k_mag == 0, 0, k_mag**power)


# =============================================================================
# Post-Processing
# =============================================================================


def _compute_aggregates(result, ndim, record):
    """Compute max/min/rms from time-series. Only computes requested keys."""
    out = {}
    for prefix in ["p"] + [f"u{a}" for a in "xyz"[:ndim]]:
        ts = result.get(prefix)
        if ts is None:
            continue
        if f"{prefix}_max" in record:
            out[f"{prefix}_max"] = np.max(ts, axis=-1)
        if f"{prefix}_min" in record:
            out[f"{prefix}_min"] = np.min(ts, axis=-1)
        if f"{prefix}_rms" in record:
            out[f"{prefix}_rms"] = np.sqrt(np.mean(ts**2, axis=-1))
    return out


def acoustic_intensity(result):
    """Compute acoustic intensity from simulation result dict.

    Temporally shifts velocity forward by dt/2 (Fourier interpolant)
    to align with pressure, then computes I = p * u per component.

    Returns dict with Ix, Iy, Iz, Ix_avg, Iy_avg, Iz_avg.
    """
    p = result["p"]
    n_time = p.shape[-1]
    freq = 2 * np.pi * np.arange(-(n_time // 2), n_time - n_time // 2) / n_time
    # DC is already 0; Nyquist (freq[0] = -π) is implicitly suppressed by np.real() below
    shift_op = np.fft.ifftshift(np.exp(1j * freq * 0.5))

    out = {}
    for a in "xyz":
        u = result.get(f"u{a}")
        if u is None:
            continue
        u_shifted = np.real(np.fft.ifft(shift_op * np.fft.fft(u, axis=-1), axis=-1))
        out[f"I{a}"] = p * u_shifted
        out[f"I{a}_avg"] = np.mean(out[f"I{a}"], axis=-1)
    return out


# =============================================================================
# MATLAB Interop
# =============================================================================


def _to_namespace(d):
    """Convert dict to SimpleNamespace."""
    return SimpleNamespace(**dict(d))


# MATLAB code uses both c0/sound_speed and rho0/density; normalize to canonical names
def _normalize_medium(m):
    d = dict(m)
    if "c0" in d and "sound_speed" not in d:
        d["sound_speed"] = d.pop("c0")
    if "rho0" in d and "density" not in d:
        d["density"] = d.pop("rho0")
    return d


def interop_sanity(arr):
    """MATLAB interop test: modify A[0,1]=99 and return, to verify column-major indexing."""
    arr = np.array(arr, dtype=float, order="F")
    arr[0, 1] = 99
    return arr


def _resolve_device(device):
    """Resolve 'auto' device: use CuPy if available, else NumPy."""
    if device == "auto":
        return "gpu" if cp else "cpu"
    return device


def create_simulation(kgrid, medium, source, sensor, device="auto", smooth_p0=False):
    """MATLAB interop: create Simulation from dicts (for step-by-step debugging).

    smooth_p0 defaults to False because the MATLAB shim handles smoothing
    before calling Python, so the solver should not re-smooth.
    """
    return Simulation(
        _to_namespace(kgrid),
        _to_namespace(_normalize_medium(medium)),
        _to_namespace(source),
        _to_namespace(sensor),
        device=_resolve_device(device),
        smooth_p0=smooth_p0,
    )


def _f_to_c_source_reorder(source, grid_shape):
    """Reorder multi-row source signals from MATLAB F-flat to C-flat mask order.

    MATLAB sends source signal rows ordered by F-flattened mask indices.
    The solver uses C-flat ordering internally.  For single-row (uniform)
    sources, no reordering is needed.
    """
    ndim = len(grid_shape)
    if ndim < 2:
        return source
    source = dict(source)  # shallow copy — don't mutate caller's dict

    for mask_key, signal_keys in [("p_mask", ["p"]), ("u_mask", ["ux", "uy", "uz"])]:
        mask_raw = source.get(mask_key)
        if mask_raw is None:
            continue
        mask = np.asarray(mask_raw, dtype=bool)
        if mask.size <= 1:
            continue
        mask_grid = mask.reshape(grid_shape)
        n_src = int(mask_grid.sum())
        if n_src < 2:
            continue

        # Build F→C permutation for mask points
        f_nz = np.where(mask_grid.ravel(order="F"))[0]
        c_nz = np.where(mask_grid.ravel())[0]
        f_equiv = np.ravel_multi_index(np.unravel_index(c_nz, grid_shape), grid_shape, order="F")
        perm = np.searchsorted(f_nz, f_equiv)

        for sig_key in signal_keys:
            sig = source.get(sig_key)
            if sig is None:
                continue
            sig = np.asarray(sig)
            if sig.ndim >= 2 and sig.shape[0] == n_src:
                source[sig_key] = sig[perm]

    return source


def simulate_from_dicts(kgrid, medium, source, sensor, device="auto", smooth_p0=False):
    """MATLAB interop entry point.

    Reorders multi-row source signals from MATLAB's F-flat mask ordering
    to the solver's C-flat ordering before running the simulation.
    """
    grid_shape = tuple(kgrid[k] for k in ["Nx", "Ny", "Nz"] if k in kgrid)
    source = _f_to_c_source_reorder(source, grid_shape)
    return create_simulation(kgrid, medium, source, sensor, device, smooth_p0=smooth_p0).run()
