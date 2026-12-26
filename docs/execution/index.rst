Execution and Scaling
=====================

The physics objects do not change when you change hardware. The keyword
arguments of ``kspaceFirstOrder()`` do.

Backend and device
------------------

Two independent choices:

* ``backend="python"`` (default) — NumPy on CPU, CuPy on GPU. Supports
  1-D, 2-D, and 3-D. This is the right default for learning and for
  machines without the C++ binaries.
* ``backend="cpp"`` — writes HDF5, runs the compiled k-Wave binary
  (2-D and 3-D only). Faster on large grids; needs the bundled binary
  and, on CPU, FFTW.

* ``device="cpu"`` (default) or ``device="gpu"``.

.. code-block:: python

   sensor_data = kspaceFirstOrder(kgrid, medium, source, sensor)  # Python, CPU

   sensor_data = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       backend="python",
       device="gpu",     # requires CuPy and a CUDA GPU
   )

   sensor_data = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       backend="cpp",
       device="cpu",     # OpenMP binary
   )

Precision
---------

The Python backend defaults to ``float64``. ``dtype="float32"`` (or
``np.float32``) halves memory and is often faster, at the cost of
rounding. The C++ backend ignores ``dtype`` and warns if you pass
anything other than float64.

.. code-block:: python

   sensor_data = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       dtype="float32",
   )

2-D to 3-D memory
-----------------

State arrays scale with the number of grid points. A 256³ float64 field
is 128 MiB; a simulation holds many of them (pressure, velocity,
density, PML, k-space operators). The PML pad with ``pml_inside=False``
adds ``2 * pml_size`` to every axis, so a 128³ user grid with the
default layer of 20 becomes 168³ internally.

Rules of thumb:

* prototype in 2-D
* move to 3-D only when out-of-plane spreading or focusing matters
* use ``dtype="float32"`` and ``pml_inside=True`` when memory is the
  limit, and keep sensors out of the interior PML
* prefer ``backend="cpp"`` for large 3-D production runs

Cluster jobs
------------

``save_only=True`` writes the C++ input file and returns without
running:

.. code-block:: python

   files = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       backend="cpp",
       save_only=True,
       data_path="/path/to/job",
   )
   print(files["input_file"], files["output_file"])

Quiet and debug
---------------

``quiet=True`` suppresses progress output. ``debug=True`` prints extra
diagnostics. Neither changes the physics.

Phase 2 of this documentation will add task-oriented recipes (OOM
debugging, GPU setup, C++ binary issues). The signatures above match
``kspaceFirstOrder()`` on current ``master``.
