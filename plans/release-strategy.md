# k-wave-python Release Strategy

## Overview

This release strategy brings the unified solver architecture to fruition.

## Version Roadmap

| Version | Milestone | Focus |
|---------|-----------|-------|
| **0.5.0** | Finalize master/main | Stabilize current codebase |
| **0.6.0** | Python Solver + Unified API + Deprecation | Python solver, `kspaceFirstOrder()` kwargs, Future warnings |
| **0.6.1** | C-order + Examples + Docs | C-order migration, 29 examples ported, 47 parity tests, docs cleanup |
| **0.6.2** | Binary refresh (sm_120 / Blackwell) | Bump URL pins to upstream v1.4.0 binaries with NVIDIA Blackwell support; closes #656, #622 |
| **0.6.3rc1** | Unified v1.4.2 binaries (superseded) | Pre-release that first shipped the unified v1.4.2 binaries; superseded by **0.7.0** |
| **0.7.0** | Unified binaries + parity fixes | **Released 2026-12-28.** Unified v1.4.2 binaries, Blackwell (`sm_120`) GPU support, C++/Python backend parity and bug fixes |
| **0.8.0** | Thermal solvers + agentic workflows + unified CLI | `bioheatExact` (#788), `kWaveDiffusion` (#789), Farid's agentic simulation workflows (#825), and a unified CLI |
| **0.9.0** | C++/CUDA monorepo + Apple Silicon MLX GPU | Fold `kspacefirstorder-unified` into `cpp/` (#840); Apple Silicon `arm64` CPU + MLX GPU backend (#790 / kspacefirstorder-unified#31) |
| **0.10.0** | Tier 2 Features + Examples | Time-reversal, rect sensors, `sound_speed_ref`, port Tier 2 examples, GPU/CuPy validation (was 0.9.0) |
| **0.11.0** | Axisymmetric Support | Axisymmetric solver in new API, port AS examples (was 0.10.0) |
| **1.0.0** | Clean Release | Remove deprecated code. Simple, readable, fast. |
| **1.x** | Incremental `nanobind` + native core | `nanobind` bindings and C/C++/CUDA core porting land across 1.x dot releases |
| **2.0.0** | Native `nanobind` bindings + performance | Completes direct in-memory C/C++/CUDA bindings via `nanobind`; MPI, Devito, multi-GPU as demand requires |

Patch versions (`0.7.1`, `0.8.1`, …) are reserved for actual bugfix/hotfix releases. Planned feature work ships as minor point releases (`0.x.0`). After v1.0.0, `nanobind` bindings and C/C++/CUDA core porting can ship incrementally as 1.x releases leading into v2.0.0.

Intel Mac Universal2 (`x86_64`) CPU support is dropped. macOS C++ coverage stays Apple Silicon `arm64` (CPU/OMP, plus MLX GPU in v0.9.0).

---

## Phase 1: v0.5.0 - Finalize master/main

**Goal:** Stabilize the current codebase and release.

**Tasks:**
1. Resolve any outstanding issues on master
2. Ensure CI passes across all platforms
3. Tag and release v0.5.0

---

## Phase 2: v0.6.0 - Native Solver + Unified API + Future

**Goal:** Ship a pure Python/CuPy native solver, create a single entry point with kwargs, and deprecate the old API. Three things in one release.

### 2a: Native Solver

A minimal, dimension-generic k-space pseudospectral solver implemented as a single `Simulation` class (~430 lines) in `kwave/solvers/kspace_solver.py`.

**Design decisions:**

- **N-D generic:** One code path handles 1D, 2D, and 3D. Dimension is auto-detected from the grid. No separate `kspaceFirstOrder1D/2D/3D` implementations — loops over `range(ndim)` handle per-axis operations (PML, velocity, density splits).

- **NumPy/CuPy backend via `self.xp`:** A single `xp` attribute toggles between NumPy and CuPy. All array operations use `xp.fft.*`, `xp.zeros()`, etc. No CUDA-specific code — CuPy's NumPy-compatible API handles GPU dispatch transparently. This gives CPU and GPU support with zero code duplication.

- **setup/step/run separation:** `setup()` builds all operators (PML profiles, k-space gradient/divergence operators, physics lambdas). `step()` advances one time step. `run()` loops to completion. This separation enables interactive debugging — inspect `sim.p`, `sim.u`, `sim.kappa` after setup, or step-by-step through the time loop.

- **Spectral differentiation via `_diff()`:** The core compute primitive. Computes `real(ifft(op * kappa * fft(f)))` — forward FFT, element-wise multiply by operator and kappa correction, inverse FFT, extract real part. Called 2×ndim times per step (gradients + divergences). Uses `xp.fft.fft/fft2/fftn` based on dimensionality. When CuPy is the backend, this uses cuFFT under the hood.

- **Split-field PML:** Each dimension has its own density split (`rho_split[i]`) and PML operator (`pml_list[i]`, `pml_sg_list[i]`). Double PML application (`pml * (pml * field - ...)`) implements second-order absorption. PML profiles are 1D arrays reshaped for broadcasting — no full-grid PML matrices.

- **Physics as lambdas:** Absorption, dispersion, and nonlinearity are set up as lambda functions during `setup()`. Disabled features return `0` (zero overhead). Power-law absorption uses fractional Laplacian operators precomputed once. This avoids if-branches in the hot loop.

- **SimpleNamespace inputs:** Takes `SimpleNamespace` objects (not kWave dataclasses directly). An adapter (`kwave_adapter.py`) bridges kWave objects to this format. This keeps the solver decoupled from the kWave class hierarchy and enables direct use from MATLAB via dict-to-namespace conversion.

- **MATLAB interop:** `simulate_from_dicts()` and `create_simulation()` accept plain dicts (from MATLAB's `py.dict()`), normalize field names (`c0` → `sound_speed`), and return results. This makes k-wave-cupy a thin MATLAB wrapper calling into k-wave-python.

**Tasks:**
1. Finalize `kwave/solvers/kspace_solver.py` — the `Simulation` class
2. Finalize `kwave/solvers/kwave_adapter.py` — bridge to kWave dataclasses
3. Finalize `kwave/solvers/native.py` — `NativeSolver` wrapper
4. Port tests, validate against MATLAB references (<2e-15 relative error)

### 2b: Unified API

**Create:** `kwave/kspaceFirstOrder.py`
```python
def kspaceFirstOrder(
    kgrid: kWaveGrid,
    medium: kWaveMedium,
    source: kSource,
    sensor: kSensor,
    *,
    # Physics (replaces SimulationOptions)
    pml_size: int | tuple = 20,
    pml_alpha: float | tuple = 2.0,
    use_sg: bool = True,
    use_kspace: bool = True,
    smooth_p0: bool = True,
    # Backend (replaces SimulationExecutionOptions)
    backend: str = "cpp",  # "cpp" or "python"
    use_gpu: bool = False,
    # Execution
    save_only: bool = False,
    data_path: str = None,
    verbose: bool = False,
    num_threads: int = None,
    device_num: int = None,
) -> dict:
```

**Simplify:** `kspaceFirstOrder2D.py` and `kspaceFirstOrder3D.py` to ~40-line wrappers
```python
def kspaceFirstOrder2D(kgrid, source, sensor, medium,
                       simulation_options=None, execution_options=None, **kwargs):
    # Unpack old options to kwargs for backward compat
    # Call kspaceFirstOrder()
```

**Create:** `kwave/solvers/serializer.py` - Simple HDF5 writer (~200 lines)

### 2c: Future Warnings

**Add Future warnings on old API:**
```python
warnings.warn(
    "SimulationOptions is deprecated. Use kspaceFirstOrder() kwargs instead. "
    "See https://waltersimson.com/k-wave-python/migration",
    FutureWarning
)
```

**Create migration guide** covering:
- Options classes → kwargs
- Entry point consolidation (kspaceFirstOrder2DC → kspaceFirstOrder with backend="cpp")
- Backend selection changes

**Tests to add:**
- `tests/test_native_solver.py` - parity with C++ backend
- `tests/test_cupy_backend.py` - GPU acceleration (when CUDA available)
- `tests/test_unified_api.py` - new kwargs API
- `tests/test_Future_warnings.py` - verify warnings emitted

---

## Point Releases

### v0.6.1 — C-order + Examples + Docs (released 2026-03-29)

Combined release: C-order migration, example restructure, parity tests, docs cleanup.

**C-order migration:**
- `kspace_solver.py`: F-order → C-order internally
- `cpp_simulation.py`: `_fix_output_order()` for C++ backend compatibility
- `kspaceFirstOrder.py`: `_reshape_sensor_to_grid()` for full-grid sensors
- F-order kept at boundaries: `matlab.py`, `cpp_simulation._write_hdf5()`, legacy API

**Example restructure:**
- 29 Tier 1 examples ported to `setup()/run()/__main__` pattern
- Flattened `examples/ported/` → `examples/`, dropped `example_` prefix
- Old subdirectory examples in `examples/legacy/`
- `run-examples.yml` triggers on PRs touching `examples/`, excludes `legacy/`

**Testing:**
- 47 parity tests passing (machine precision), 6 skipped (missing refs)
- 3D PML fix: MATLAB defaults to pml_size=10 for 3D
- Table-driven parametrized test framework

**Docs & infra cleanup:**
- README: Python-first framing, both backends described
- Dev docs: simplified setup with `uv sync`, removed outdated sections
- macOS C++ hint in executor.py (scoped to linker errors)
- Deleted: Makefile, Dockerfile, run_examples.py, notebook pipeline, dead CI workflows

### v0.6.2 — Binary refresh (sm_120 / Blackwell)

**Goal:** Ship `kwave/__init__.py` URL pins that point at fixed upstream binaries with sm_120 / Blackwell support, the macOS HDF5 ABI refresh, and the macOS fast-math fix.

**What actually shipped (retrospective):** v1.4.0 had to be revoked due to packaging regressions and a numerical bug. v0.6.2 ships against **v1.4.1** instead. Summary:

- **Linux binaries** — `v1.4.1` rebuilt with static CUDA + cufft + FFTW + libstdc++ on ubuntu-22.04 (glibc 2.35 floor), restoring the plug-and-play property the legacy Makefile build had. Permanent regression guard added via `scripts/check-linux-binary-deps.sh` in the unified repo. Fixed in [kspacefirstorder-unified#15](https://github.com/waltsims/kspacefirstorder-unified/issues/15) and [#16](https://github.com/waltsims/kspacefirstorder-unified/pull/16).
- **macOS OMP** — `v1.4.1` picks up the fast-math fix ([k-wave-omp-darwin#4](https://github.com/waltsims/k-wave-omp-darwin/pull/4)) that prevents NaNs in absorbing-media simulations on arm64. ABI refresh (`libhdf5.320.dylib`) preserved from v1.4.0; closes [#661](https://github.com/waltsims/k-wave-python/issues/661).
- **Windows OMP + CUDA** — both pinned to **v1.3.0** for this release. v1.4.x windows builds switched compiler/OpenMP/FFT/CUDA-runtime stacks but neither bundles its runtime DLLs. v1.3.0 binaries are self-contained with the Intel-era DLL bundle (shipped via `WINDOWS_DLLS` with the OMP request and used by both `.exe` files since they share `kwave/bin/windows/`). OMP DLL bundling fix landed in [kspacefirstorder-unified#14](https://github.com/waltsims/kspacefirstorder-unified/issues/14) (awaiting production validation); CUDA bundling tracked in [kspacefirstorder-unified#17](https://github.com/waltsims/kspacefirstorder-unified/issues/17). Pin was flipped in `v0.6.3rc1` and shipped in v0.7.0 after both Windows flavors were validated end-to-end.
- **Chmod fix** — independent fix for `download_binaries` not setting the exec bit on Linux/macOS, surfaced during v0.6.2 validation on Colab ([#741](https://github.com/waltsims/k-wave-python/pull/741)).
- **Intel Mac guard** — `kwave/__init__.py` now emits a `RuntimeWarning` and skips the darwin OMP download on `darwin` x86_64, since the v1.4.x darwin binary is arm64-only. Intel Mac Universal2 support is dropped; macOS C++ coverage stays Apple Silicon `arm64`.

**Closes:** [#622](https://github.com/waltsims/k-wave-python/issues/622), [#656](https://github.com/waltsims/k-wave-python/issues/656), [#661](https://github.com/waltsims/k-wave-python/issues/661), [#738](https://github.com/waltsims/k-wave-python/issues/738), [#740](https://github.com/waltsims/k-wave-python/issues/740).

**Out of scope:** Darwin x86_64 (Intel Mac) coverage — v1.4.x OMP-darwin is arm64-only. Intel Mac Universal2 support is dropped.

---

### v0.7.0 — Unified v1.4.2 binaries + Blackwell + C++/Python parity (released 2026-12-28)

**Released** on [GitHub Releases](https://github.com/waltsims/k-wave-python/releases/tag/v0.7.0) and [PyPI](https://pypi.org/project/k-wave-python/0.7.0/). Promoted the work staged as v0.6.3, shipped the binary work that was ready in `v0.6.3rc1` together with the bug fixes reported since v0.6.2, and superseded `v0.6.3rc1`. The Tier 2 features originally planned for 0.6.3/0.6.4 move to v0.10.0.

**Binaries (first shipped in `v0.6.3rc1`):**
- All platforms download from the unified `kspacefirstorder-unified` v1.4.2 release; the Windows OMP/CUDA pins and the five per-platform mirror repos are gone ([kspacefirstorder-unified#13](https://github.com/waltsims/kspacefirstorder-unified/issues/13)).
- CUDA binaries cover compute capability 7.5+ through every Blackwell (`sm_120`) variant, with a runtime warning on older GPUs.

**Backend parity (`kspaceFirstOrder()`, `backend="cpp"` vs `backend="python"`):**
- cpp sensor time series are `(n_sensor, Nt)` in C-order sensor order (#760, #806).
- cpp time-varying sources are scaled before writing, and per-point signals follow the source-index order (#785).
- cpp honours `sensor.record` and `record_start_index` (#809); 1D raises a clear error.
- cpp staggered density no longer wraps around at the last grid plane (#808).
- cpp returns only the velocity components requested in `sensor.record`, and expands `u_final` across active axes ([#837](https://github.com/waltsims/k-wave-python/pull/837)).
- Python additive pressure sources use `dx` for every density split, as MATLAB and the binary do.
- Python `*_final` fields cover the full grid with `pml_inside=True`, and are stripped with `pml_inside=False` even when `pml_alpha=0`; 1D sensor aggregates are not PML-stripped (#826).
- Python accepts `u_non_staggered`; unsupported `sensor.record` fields raise instead of being dropped.

**Legacy path and utilities:**
- Legacy Python bridge: scalar `pml_size`, `pml_inside=False` padding.
- Legacy source scaling with per-voxel signals in heterogeneous media (#807).
- `load_image()` uses Pillow instead of `opencv-python` ([#831](https://github.com/waltsims/k-wave-python/pull/831)); big-endian 16-bit TIFFs scale instead of clipping ([#836](https://github.com/waltsims/k-wave-python/pull/836)).
- `interp_cart_data` linear mode (#572, part), `make_multi_bowl` inputs (#469), zero-phase `filter_time_series` (#810), `apply_filter` high-pass sign and band-pass shape, phased-array example axes (#522).

**Infrastructure:** CI repaired (MATLAB reference collection, link check); Dependabot grouped and tracking GitHub Actions. Modal GPU CI smoke-tests `backend="cpp"` and `backend="python"` on real CUDA hardware ([#829](https://github.com/waltsims/k-wave-python/pull/829)). PyPI Trusted Publishing (OIDC) publishes from GitHub Releases ([#832](https://github.com/waltsims/k-wave-python/pull/832)).

### v0.8.0 — Thermal solvers + agentic workflows + unified CLI

**Goal:** Pull forward community thermal solver PRs alongside Farid's agentic simulation workflows and a unified CLI. All of this work is pure Python with optional CuPy, so v0.8.0 can ship without blocking on cross-OS C++/CUDA packaging.

**Thermal solvers:**
- [`bioheatExact`](https://github.com/waltsims/k-wave-python/pull/788) — Fourier solver for constant-source Pennes bioheat.
- [`kWaveDiffusion`](https://github.com/waltsims/k-wave-python/pull/789) — thermal diffusion solver, with optional CuPy.

**Agentic workflows + unified CLI** ([PR #825](https://github.com/waltsims/k-wave-python/pull/825)):

Command-line and agent-facing tools for planning and running k-wave simulations from a configuration, built on the v0.6 `kspaceFirstOrder()` API.

```bash
# Validate inputs and resolve defaults without running the solver
kwpy plan config.json

# Run a simulation from a config file
kwpy run config.json --out run-001
```

**Features:**
- Unified CLI (`kwpy`) plus `kwave.agent.plan()` / `kwave.agent.run()`
- JSON config files for simulation parameters
- Supports both `python` and `cpp` backends
- Structured JSON responses, run directories, and replayable resolved configs

### Feature scope: agent API vs. Python API vs. removal

**PROPOSED, pending maintainer decision.** [#825](https://github.com/waltsims/k-wave-python/pull/825) wraps only unified `kspaceFirstOrder()`. Features below are outside that surface today. Not every item needs agent support.

| Feature | Current status in k-wave-python | Proposed scope (agent / Python-only / deprecate) | Target release | Rationale |
|---------|---------------------------------|--------------------------------------------------|----------------|-----------|
| Axisymmetric (`kspaceFirstOrderASC`) | Legacy AS API only. C++ OMP/CUDA via HDF5 (`axisymmetric_flag`). No Python AS solver. Unified `kspaceFirstOrder()` has no AS mode (`cpp_simulation` writes `axisymmetric_flag: 0`). Stokes absorption only (`alpha_power = 2`). | **PROPOSED:** agent, after AS is on the unified API | v0.11.0 | Already scheduled: axisymmetric in the new API, then port AS examples. Agent follows that wiring. |
| Elastic simulations | Not implemented. `kWaveMedium` elastic properties raise `NotImplementedError`. `kWaveSimulation` asserts elastic unsupported. Unified C++ path writes `elastic_flag: 0`. No `pstdElastic*` solver. | **PROPOSED:** deprecate / remove stubs | v1.0.0 | Never shipped. Dead flags and accessors. Revisit only if an elastic solver is added later. |
| Transducers (`NotATransducer` / `kWaveTransducerSimple`) | Legacy 2D/3D C++ path expands the object to masks and writes transducer HDF5 flags. Unified `kspaceFirstOrder()` types `NotATransducer` but does not expand it. Python solver has no transducer path. [#825](https://github.com/waltsims/k-wave-python/pull/825) schema has no transducer fields. `kWaveTransducerSimple` is 3D, `radius = inf` only. | **PROPOSED:** Python-only (legacy); no agent schema | keep through 0.x; drop at v1.0.0 if `kWaveArray` covers the ultrasound examples | MATLAB-era object. Agent JSON stays masks + signals. Prefer `kWaveArray` for new work. |
| `kWaveArray` (off-grid arrays) | Helper builds a binary mask plus per-point weighted signals (`get_distributed_source_signal`) and recombines sensor data (`combine_sensor_data`). `kspaceFirstOrder()` can run those arrays if the caller supplies them. [#825](https://github.com/waltsims/k-wave-python/pull/825) accepts binary masks and `(n_source, Nt)` signals, with no `kWaveArray` schema. Helpers default to F-order; pass `order="C"` for the unified solver and agent path. Vectorized BLI weights landed in [#851](https://github.com/waltsims/k-wave-python/pull/851) ([#850](https://github.com/waltsims/k-wave-python/issues/850)). | **PROPOSED:** agent, via offline mask + sparse weights; `kWaveArray` stays a Python helper | C-order rewrite at v1.0.0; weight cache [#342](https://github.com/waltsims/k-wave-python/issues/342)/[#730](https://github.com/waltsims/k-wave-python/issues/730) | `kWaveArray` runs offline, not at sim time. Build the array once for a given grid, compute off-grid weights, and save a binary mask plus a sparse weight matrix (`n_elements` × `n_mask_points`). The agent config points at that mask and weights. Sources: weights times per-element signals gives distributed signals. Sensors: the solver records at the mask; the weights combine recordings into element signals as post-processing. Weights depend only on grid and geometry, so one file serves every shot. See [#342](https://github.com/waltsims/k-wave-python/issues/342)/[#730](https://github.com/waltsims/k-wave-python/issues/730) (weight caching and a precomputed combine), [#850](https://github.com/waltsims/k-wave-python/issues/850)/[#851](https://github.com/waltsims/k-wave-python/pull/851), and [#846](https://github.com/waltsims/k-wave-python/issues/846) (element grouping). |
| Sensor directivity and frequency response | Fields exist on `kSensor`. Directivity is checked/expanded on the legacy 2D path; HDF5 writer does not serialize directivity. Frequency-response Gaussian filter is commented out in `executor.py`. Unified `kspaceFirstOrder()` ignores both. | **PROPOSED:** agent, once the unified solver applies them | v0.10.0 | Already on the Tier 2 list (`sd_sensor_directivity_2D`, `ivp_sensor_frequency_response`). Frequency response is post-processing and fits a JSON config. Directivity emerges physically from multi-point elements ([#846](https://github.com/waltsims/k-wave-python/issues/846)); `sensor.directivity` is only a single-point shortcut. |
| Heterogeneous `alpha_power` | `kWaveMedium` types allow arrays. Python solver and unified C++ path use the first element only. Legacy fluid check requires a scalar. [#825](https://github.com/waltsims/k-wave-python/pull/825) rejects non-scalar `alpha_power`. Heterogeneous absorption is `alpha_coeff`. | **PROPOSED:** Python-only, scalar only; do not add array `alpha_power` | — | Matches MATLAB k-Wave (scalar `y`). Silent first-element use is a bug to reject, not a feature to grow. |
| Time reversal | `sensor.time_reversal_boundary_data` deprecated since 0.4.1. `TimeReversal` calls legacy `kspaceFirstOrder2D`/`3D` with options objects. Not wired through `kspaceFirstOrder()`. | **PROPOSED:** Python-only | v0.10.0 (`TimeReversal` on the unified solver) | Two-run reconstruction, not a single `plan`/`run` config. Agent stays a forward-simulation surface; callers can feed reversed Dirichlet data as a second run. |

### v0.9.0 — C++/CUDA monorepo + Apple Silicon MLX GPU

**Goal:** Fold the C++/CUDA solver source and multi-platform CI builds into `k-wave-python`, attach binary assets to `k-wave-python` GitHub Releases, and land Apple Silicon MLX GPU support. Tracked in [Issue #840](https://github.com/waltsims/k-wave-python/issues/840).

**Monorepo ([#840](https://github.com/waltsims/k-wave-python/issues/840)):**
- Port `kspacefirstorder-unified` C++/CUDA source, build scripts, and multi-platform CI into `k-wave-python` under `cpp/`, keeping `kwave/` clean and readable.
- Auto-attach platform binary assets (OMP for Linux/macOS arm64/Windows, CUDA for Linux/Windows `sm_75`–`sm_120`, Windows runtime DLLs) to `waltsims/k-wave-python` GitHub Releases.
- Point `kwave/__init__.py` binary downloads at `waltsims/k-wave-python` Releases. Pure-Python wheels stay lightweight; the download fallback remains.

**Apple Silicon `arm64` CPU + MLX GPU:**
- Keep the existing Apple Silicon `arm64` OMP CPU binary.
- Land [PR #790](https://github.com/waltsims/k-wave-python/pull/790) / [kspacefirstorder-unified#31](https://github.com/waltsims/kspacefirstorder-unified/pull/31): `backend="cpp"`, `device="gpu"` on Apple Silicon uses `kspaceFirstOrder-MLX`.
- Intel Mac Universal2 (`x86_64`) support is dropped.

Long-term `nanobind` bindings and compiled-wheel packaging are documented in the Post-1.0 / v2.0.0 section below. They can start landing in 1.x and are out of scope for v0.9.0.

### v0.10.0 — Tier 2 Features + Examples + GPU/CuPy Validation

**Goal:** Add solver features needed by Tier 2 examples and port those examples. Shifted from v0.9.0.

**Features to add:**
- **Time-reversal reconstruction** — needed by PR examples (`pr_2D_TR_*`, `pr_3D_TR_*`)
- **Rectangular/corner sensor masks** — needed by 5 examples
- **`sound_speed_ref`** — needed by `tvsp_slit_diffraction`
- **Frequency-response sensor** — needed by `ivp_sensor_frequency_response`
- **Directional sensor** — needed by `sd_sensor_directivity_2D`

**Also:**
- GPU/CuPy validation (29 examples ready)
- Real-world validation (published paper simulations)
- Consolidate test infrastructure (`tests/integration/` + `test_example_parity.py`)

**Simplification targets:**
- Delete `examples/legacy/` once all examples are ported or confirmed obsolete
- Remove unused MATLAB collector infrastructure if parity tests replace it
- Audit `kWaveSimulation_helper/` — delete helpers superseded by `kspaceFirstOrder()`

### v0.11.0 — Axisymmetric Support

Shifted from v0.10.0. Axisymmetric = dimensionality reduction (3D→2D or 2D→1D). Not a separate solver — wrapper around `kspaceFirstOrder()` with radial symmetry terms added to the wave equation.

**macOS:** Apple Silicon `arm64` CPU/OMP stays supported, and MLX GPU ships in v0.9.0. Intel Mac Universal2 (`x86_64`) support is dropped. CUDA on macOS remains infeasible.

---

## Binary distribution maintenance (no fixed version)

Work on the binary side that doesn't need its own k-wave-python release — it gets picked up by whatever version bump happens to be in flight. After v0.9.0, that pipeline lives in `cpp/` and attaches assets to `waltsims/k-wave-python` Releases.

### Mirror consolidation (kspacefirstorder-unified#13) — done in v0.6.3rc1 / v0.7.0

The 5 per-platform mirror repos were collapsed into the unified repo with binary release v1.4.2; `URL_DICT` in `kwave/__init__.py` points at it. v0.9.0 moves those assets onto `k-wave-python` Releases ([#840](https://github.com/waltsims/k-wave-python/issues/840)).

### Static-link Windows binaries (v1.5 follow-up)

The v0.6.2 ship used the **bundle** approach for Windows OMP (DLLs alongside the .exe) because static-linking on Windows MSVC is more complex (`/MT` for CRT, vcpkg static port for FFTW, `VCOMP140` static linking is awkward, may need LLVM OpenMP). The Linux fix in unified#15 already uses static linking; Windows should follow once the broader v1.5 static-linking discipline is in scope. Track alongside the v0.9.0 monorepo since both are "tidy up the binary pipeline" work.

---

## Phase 3: v1.0.0 - Clean Release

**Goal:** Simple, readable, fast. Remove all deprecated code.

**Delete:**
- `kwave/options/simulation_options.py`
- `kwave/options/simulation_execution_options.py`
- `kwave/kWaveSimulation.py`
- `kwave/kWaveSimulation_helper/` (entire directory)
- `kwave/solvers/base.py`, `cpp.py`, `native.py`, `kwave_adapter.py`
- Unused helpers in `kwave/utils/checks.py` (deprecated in v0.8.0, [#861](https://github.com/waltsims/k-wave-python/issues/861)):
  `enforce_fields`, `enforce_fields_obj`, `check_field_names`, `check_str_eq`, `check_str_in`, `is_unix`, `check_factors`, `check_divisible`.

**Keep simplified:**
- `kwave/kspaceFirstOrder.py` (~200 lines)
- `kwave/kspaceFirstOrder2D.py` (~40 lines, compat wrapper)
- `kwave/kspaceFirstOrder3D.py` (~40 lines, compat wrapper)
- `kwave/solvers/simulation.py` (~500 lines)
- `kwave/solvers/serializer.py` (~200 lines)

**Impact:** ~5700 lines → ~1200 lines (-79%)

### Memory Layout and Indexing (v1.0.0)

By v1.0.0, the F→C migration from v0.6.1 should be complete. What remains:

- **C++ HDF5 serialization** (`cpp_simulation.py`) — F-order + 1-based. Remains the default C++ IPC path at v1.0.0. `nanobind` bindings can replace it incrementally across 1.x releases, with v2.0.0 completing the cutover.
- **MATLAB interop** (`simulate_from_dicts`) — converts F→C on input, C→F on output. Single conversion boundary.
- **kWaveArray** — rewrite `combine_sensor_data` and `get_distributed_source_signal` to use `np.where` (0-based) and C-order. Weight caching and a precomputed combine: [#342](https://github.com/waltsims/k-wave-python/issues/342), [#730](https://github.com/waltsims/k-wave-python/issues/730).
- **sensor.record_start_index** — require 0-based (deprecated 1-based in v0.6.1).

**Principle:** Python-native (C-order, 0-based) everywhere internally. MATLAB compatibility at two explicit boundaries: (1) `simulate_from_dicts` for k-wave-cupy interop, (2) `cpp_simulation._write_hdf5` for the C++ binary until `nanobind` bindings replace that path across 1.x / v2.0.0.

---

## Post-1.0: v2.0.0 Vision (Native `nanobind` Bindings & Performance)

**Goal:** Native C/C++/CUDA bindings and speed-of-light performance, confirmed as the long-term architecture after v0.7.0 (2026-12-28). Cross-referenced from [Issue #840](https://github.com/waltsims/k-wave-python/issues/840). `nanobind` bindings and C/C++/CUDA core porting can roll out incrementally across 1.x dot releases leading into v2.0.0. Decisions on MPI, Devito, and multi-GPU still follow real profiling data and user demand.

### Long-term architecture

v0.9.0 folds the C++/CUDA source into `cpp/` and keeps the current download-and-run binary path. After v1.0.0, Python can start talking to that core through `nanobind` without waiting for a single v2.0.0 cutover:

- **Eliminate the HDF5 file-based IPC schema** in favor of direct in-memory Python bindings using **`nanobind`** (explicitly `nanobind`, not `pybind11`).
- **Port core simulation logic down into C/C++ and CUDA** for speed-of-light performance, while keeping a clean, minimal, human-readable architecture so academics and contributors can still read, learn from, and extend both the native core and the Python interface.
- **Keep `kwave/` as the readable Python surface.** Native code lives beside it; the Python API stays the teaching and contribution path.
- **Ship incrementally across 1.x.** Bindings, kernels, and fused steps can land in 1.x releases. v2.0.0 is the completed native-bindings architecture.

**`nanobind` solver path:**

Standalone module parallel to the native solver. Strangler fig pattern — mirrors `Simulation` class structure, replaces hot kernels one at a time. Each step can ship in a 1.x release:

1. Kernel library: Individual CUDA kernels (`spectral_diff`, `momentum_step`, `mass_step`, `eos_step`) callable from Python via `nanobind` `nb::ndarray`, zero-copy with CuPy via DLPack
2. Fused step: Entire `step()` as single C++ method
3. Full C++ loop: Time-stepping loop in C++, Python calls `run()` once

### Future packaging challenge (document now, solve later)

`nanobind` compiled extensions require shipping compiled binaries inside platform-specific wheels. CUDA fat binaries (`sm_75`–`sm_120` + cuFFT/HDF5/FFTW/Windows DLLs) can easily exceed PyPI's 100 MB default wheel size limit. This is **not implemented now**. Before shipping compiled wheels we need a dedicated distribution strategy, for example:

- Platform-specific wheels / GitHub Releases
- Split CPU vs CUDA packages
- External wheel indexes
- PyPI size-quota increases

Until that strategy is chosen, v0.9.0 keeps lightweight pure-Python wheels and downloads native binaries from GitHub Releases.

### Scale features (if pursued)

| Feature | Technology | Benefit |
|---------|-----------|---------|
| Devito solver | Devito + mpi4py | Stencil-based solver for very large domains, MPI-enabled |
| Custom CUDA kernels | `nanobind` + cuFFT | Kernel fusion (~1.5-3x over CuPy), eliminate CuPy dependency |
| MPI parallelism | mpi4py + CuPy | Multi-node domain decomposition for large 3D grids |
| Multi-GPU (single node) | cupyx.distributed / NCCL | Split grid across GPUs within one machine |

**Decision criteria:**
- Profile real workloads on 1.0 to identify actual bottlenecks
- Measure CuPy overhead vs theoretical peak to decide if kernel fusion is worth it
- User feedback on what performance improvements matter most
- Evaluate whether CuPy's multi-platform support (NVIDIA + AMD ROCm) outweighs custom CUDA gains

**Devito solver (if pursued):**

Optional extra: `pip install k-wave-python[devito]`

```python
result = kspaceFirstOrder(kgrid, medium, source, sensor,
                          backend="devito", use_mpi=True)
```

---

## Testing Strategy

**Current (v0.7.0):**
- Multi-platform pytest (Windows, Ubuntu, macOS) × Python 3.10-3.13 (12-job matrix)
- MATLAB reference tests via CI (66 collectors → `.mat` fixtures)
- `test_example_parity.py` — 47 table-driven parity tests against MATLAB refs
- `test_native_solver.py` — 33 tests for Python backend
- Weekly example runner (`run-examples.yml`)
- `matlab_parity` marker for selective runs
- Modal GPU CI smoke tests for `backend="cpp"` and `backend="python"` ([#829](https://github.com/waltsims/k-wave-python/pull/829))

**v0.8.0 (thermal solvers + agentic workflows):**
- Tests for `bioheatExact` and `kWaveDiffusion`
- CLI / `kwave.agent` plan-and-run coverage

**v0.9.0 (C++/CUDA monorepo + MLX):**
- Multi-platform CI builds of OMP and CUDA binaries from `cpp/`
- Release workflow attaches binary assets to `k-wave-python` GitHub Releases
- Apple Silicon MLX GPU smoke tests

**v0.10.0 (Tier 2 features):**
- Parity tests for time-reversal, rect sensors, etc.
- GPU/CuPy validation

**v0.11.0 (axisymmetric):**
- MATLAB reference tests for `at_circular_piston_AS`, `at_focused_bowl_AS`

**1.x (`nanobind` rollout):**
- Parity tests for each `nanobind` binding or native-core slice as it lands

---

## Implementation Order

1. ~~v0.5.0~~ ✅ Stabilize master
2. ~~v0.6.0~~ ✅ Python solver + unified API + deprecations
3. ~~v0.6.1~~ ✅ C-order + examples + docs cleanup
4. ~~v0.6.2~~ ✅ Binary refresh (sm_120 / Blackwell)
5. ~~v0.6.3rc1~~ superseded by v0.7.0
6. ~~v0.7.0~~ ✅ Unified v1.4.2 binaries + Blackwell + C++/Python parity fixes (released 2026-12-28)
7. **Next:** v0.8.0 — Thermal solvers (#788, #789) + agentic simulation workflows (#825) + unified CLI
8. **Then:** v0.9.0 — C++/CUDA monorepo (#840) + Apple Silicon MLX GPU (#790)
9. **Then:** v0.10.0 — Tier 2 features + examples + GPU/CuPy validation
10. **Then:** v0.11.0 — Axisymmetric support
11. **Then:** v1.0.0 — Clean release (delete deprecated code)
12. **Then:** 1.x — Incremental `nanobind` bindings and C/C++/CUDA core porting
13. **Then:** v2.0.0 — Completed native `nanobind` C/C++/CUDA bindings and performance

Patch versions (`0.7.1`, `0.8.1`, …) stay reserved for bugfix/hotfix releases. Intel Mac Universal2 support is dropped.
