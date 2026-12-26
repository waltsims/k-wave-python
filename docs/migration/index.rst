Migration Guide
===============

Current code should call ``kspaceFirstOrder()``. This page is for
scripts that still use ``kspaceFirstOrder2D``, ``kspaceFirstOrder3D``,
``SimulationOptions``, or ``SimulationExecutionOptions``.

Those legacy entry points still run and emit ``FutureWarning``. They
are not part of the learning path.

What changed
------------

The legacy 2-D call looked like this:

.. code-block:: python

   from kwave.kspaceFirstOrder2D import kspaceFirstOrder2D
   from kwave.options.simulation_execution_options import SimulationExecutionOptions
   from kwave.options.simulation_options import SimulationOptions

   simulation_options = SimulationOptions(
       pml_inside=False,
       pml_size=20,
       smooth_p0=True,
       save_to_disk=True,
   )
   execution_options = SimulationExecutionOptions(is_gpu_simulation=False)
   sensor_data = kspaceFirstOrder2D(
       kgrid, source, sensor, medium, simulation_options, execution_options
   )

The unified call takes the same four physics objects — **grid, medium,
source, sensor** — and keyword arguments instead of option classes:

.. code-block:: python

   from kwave.kspaceFirstOrder import kspaceFirstOrder

   sensor_data = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       pml_inside=False,
       pml_size=20,
       smooth_p0=True,
       backend="python",
       device="cpu",
   )

Note the argument order. Legacy functions take
``(kgrid, source, sensor, medium, ...)``. The unified function takes
``(kgrid, medium, source, sensor, ...)``.

Dimensionality comes from ``kgrid``. There is no separate 2-D / 3-D
function to choose.

Option mapping
--------------

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Legacy
     - Unified
   * - ``SimulationOptions.pml_size``
     - ``pml_size=``
   * - ``SimulationOptions.pml_alpha``
     - ``pml_alpha=``
   * - ``SimulationOptions.pml_inside``
     - ``pml_inside=``
   * - ``SimulationOptions.smooth_p0``
     - ``smooth_p0=``
   * - ``SimulationOptions.use_sg``
     - ``use_sg=``
   * - ``SimulationOptions.use_kspace``
     - ``use_kspace=``
   * - ``SimulationOptions.data_cast``
     - ``dtype=`` (set this yourself; the helper does not map it)
   * - ``SimulationExecutionOptions.is_gpu_simulation``
     - ``device="gpu"``
   * - C++ / CUDA binary flags
     - ``backend="cpp"``, ``device=``
   * - ``save_to_disk_exit``
     - ``backend="cpp"``, ``save_only=True``

``kwave.compat.options_to_kwargs`` converts existing option objects:

.. code-block:: python

   from kwave.compat import options_to_kwargs
   from kwave.kspaceFirstOrder import kspaceFirstOrder
   from kwave.options.simulation_execution_options import SimulationExecutionOptions
   from kwave.options.simulation_options import SimulationOptions

   sim_opts = SimulationOptions(smooth_p0=False, pml_inside=True)
   exec_opts = SimulationExecutionOptions(is_gpu_simulation=False)
   kwargs = options_to_kwargs(simulation_options=sim_opts, execution_options=exec_opts)
   sensor_data = kspaceFirstOrder(kgrid, medium, source, sensor, **kwargs)

Legacy examples
---------------

Scripts under :ghdir:`examples/legacy` still use the old API. Ported
examples in :ghdir:`examples` use ``kspaceFirstOrder()``. Prefer the
ported files when you copy a pattern into new work.

Time reversal
-------------

``sensor.time_reversal_boundary_data`` is deprecated. Reconstruction
goes through :class:`~kwave.reconstruction.time_reversal.TimeReversal`.
That class still accepts the legacy simulation functions; a unified
``kspaceFirstOrder()`` path is a Phase 2 documentation and API task.
See :doc:`../reconstruction/time_reversal`.

API pages for the legacy surface:

* :doc:`../kwave.kspaceFirstOrder2D`
* :doc:`../kwave.kspaceFirstOrder3D`
* :doc:`../kwave.options`
* :doc:`../kwave.kWaveSimulation`
