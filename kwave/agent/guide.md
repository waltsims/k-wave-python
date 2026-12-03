# Using k-wave-python from an agent

Use the same Python library contract from a script or the terminal:

- Python: `from kwave.agent import plan, run, inspect_run`.
- Checkout: `./kwpy plan config.json`, `./kwpy run config.json --out run-001`, `./kwpy inspect run-001`.
- Installed package: use `kwpy` in place of `./kwpy`.
- `kwpy docs` returns this guide in a JSON envelope.

Install the checkout with `uv sync --extra test --extra dev`. The executable
`./kwpy` uses the checkout's .venv when available. From a package installation,
`pip install k-wave-python` provides the `kwpy` console entry point in versions
containing this interface.

## Configuration

Each configuration contains grid, medium, source, sensor and options objects.
Unknown fields are errors. Lengths use metres, time uses seconds, pressure uses
pascals, density uses kg/m³ and sound speed uses m/s. Absorption coefficients use
the existing k-Wave convention, dB/(MHz^y cm).

```json
{
  "schema_version": 1,
  "grid": {"N": [64, 64], "spacing": [0.0001, 0.0001], "Nt": 100, "dt": 0.00000001},
  "medium": {"sound_speed": 1500, "density": 1000},
  "source": {"p0": {"path": "p0.npy"}},
  "sensor": {"record": ["p"]},
  "options": {"backend": "python", "device": "cpu", "pml_size": 10, "smooth_p0": false}
}
```

Provide grid Nt/dt, or cfl/t_end to derive them. Planning writes explicit Nt/dt.
Source and heterogeneous medium arrays must match grid.N exactly. Use JSON
arrays or numeric .npy references; .npy paths resolve relative to the configuration
file. Python mappings resolve paths against the working directory. Pickled arrays
are rejected. Planning records SHA256 hashes and execution checks them again.

Supported medium fields: sound_speed, density, alpha_coeff, alpha_power,
alpha_mode and BonA. Supply alpha_power with alpha_coeff. Density defaults to
1000 kg/m³. Supported sources: p0, p/p_mask/p_mode and
ux/uy/uz/u_mask/u_mode. Source masks are binary; signals have shape (time,)
or (1 or number_of_source_points, time). Signal rows follow C-flattened mask
order. Modes are additive, additive-no-correction and dirichlet.

A missing sensor mask records every point of the original user grid. Sensor masks
can be binary grid arrays or Cartesian coordinates of shape (dimension, points).
Cartesian coordinates use metres relative to the grid centre. record_start_index
is 1-based. Python supports p, u, u_staggered, component fields such as ux,
pressure/velocity _max, _min, _rms and _final fields, plus I and I_avg.
Planning expands component shorthands and rejects unsupported names.

Options mirror the unified Python API: pml_size, pml_alpha, pml_inside, use_sg,
use_kspace, smooth_p0, backend, device, dtype, num_threads, device_num and
binary_path. Planning resolves the solver defaults, including PML and smoothing;
inspect the resolved options before running. Output paths belong to run(), not
the simulation configuration.

## Plan, run and inspect

```python
from kwave.agent import plan, run, inspect_run

resolved = plan("config.json")
print(resolved.to_json())
manifest = run(resolved, "run-001")
verified = inspect_run("run-001")
```

plan() validates through the library's validate_simulation() without stepping the
solver. It checks array files, shapes, source signals, recording fields, backend
availability and known unsupported combinations. It returns a frozen object;
to_dict() returns an independent copy. Save to_json() to replay the resolved plan.

Memory estimates include the expanded PML grid, real and complex work arrays,
sensor time series (including those retained for aggregate outputs), and output
copies. They exclude allocator and FFT-library overhead. They are not a
peak-memory guarantee. Runtime is left unspecified because it depends on hardware.
A valid plan is not proof of physical accuracy: check grid convergence, source
bandwidth, boundary placement and the resulting fields.

run() reserves a new output directory. Existing directories are never overwritten.
It copies referenced inputs into inputs/, writes resolved.json, and runs that
snapshot. Separate output directories support independent parallel processes.
A successful run writes arrays and manifest.json; a failed run leaves failure.json
and its inputs for diagnosis. Move the whole directory to preserve relative paths.
Replay with `kwpy run run-001/resolved.json --out run-002`.

The manifest records the resolved config, warnings, versions, binary hash when
applicable, and each array's path, SHA256, shape, dtype, units and axes. Non-finite
outputs are flagged. inspect checks output integrity before returning the manifest.
Read the recorded axes and sensor_order before plotting. Python pressure time
series are (sensor, time), with C-ordered binary sensors or input Cartesian order.
Velocity manifests identify spatial staggering; velocity and pressure are also
staggered in time. Intensity outputs use the solver's temporal alignment.

## Backend boundaries

Python CPU supports 1D/2D/3D, float32/float64, heterogeneous media, absorption,
nonlinearity, initial-pressure and time-varying pressure/velocity sources.
Python GPU requires a working CuPy/CUDA installation. GPU numeric parity needs
testing on GPU hardware.

The current C++ adapter exposes 2D/3D initial-pressure simulations with binary
pressure sensors. Unsupported recording overrides and time-varying sources are
rejected rather than silently ignored. C++ outputs retain the current solver's
(time, sensor) layout and F sensor order, recorded in the manifest; the ambiguous
case sensor_count == Nt is rejected. A single sensor may yield a squeezed time
axis. C++ precision is controlled by its binary. GPU binary availability does not
guarantee driver/runtime compatibility.

Known upstream PML issues also require rejecting inside-PML final fields,
final fields with disabled absorption on padded axes, and 1D outside-PML
aggregates. These restrictions are explicit errors, pending upstream fixes.
Legacy transducers, reconstruction, elastic and axisymmetric APIs remain available
through their existing Python interfaces; this configuration describes the unified
kspaceFirstOrder solver.

Importing kwave currently retains the package's existing first-use binary-download
behavior. Prepare the installation before offline use.

## JSON and errors

Successful commands write exactly one JSON document to stdout, with status, step,
result, derived, warnings and errors. Help is ordinary CLI text. run emits JSONL
started/progress/completed events on stderr; use --events FILE for a separate,
new event file. Python emits timestep progress even in quiet mode. C++ emits
lifecycle events only.

Exit codes: 0 success (including warnings), 2 input/configuration error,
3 I/O error, 4 unavailable backend, 5 simulation failure.
KWaveInputError subclasses ValueError and carries code, field, value, constraint
and suggestion. CFL warnings use the same library rule in plan and run.

## Reproducible recipes and evaluation

Run `uv run examples/agent_recipes.py --out recipes` to generate and execute a
tiny CPU initial-pressure example, heterogeneous absorbing medium, time-varying
pressure source, and saved-result plotting. The script checks a deliberately
invalid sensor mask and saves pressure.png. The tests exercise these workflows,
CLI parsing, input changes, output integrity, concurrent runs, and direct-solver
parity. This is a deterministic workflow evaluation; measure autonomous agents
separately with the same tasks.
