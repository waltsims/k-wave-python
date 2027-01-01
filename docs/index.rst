k-Wave-python
=============

k-Wave-python is a Python implementation of `k-Wave <http://www.k-wave.org/>`_,
a toolbox for time-domain acoustic and ultrasound simulation. Waves are
advanced with the k-space pseudospectral method: spatial derivatives come
from FFTs, and time is stepped with a k-space corrected scheme. The same
four objects describe every run, from a 1-D photoacoustic pulse to a 3-D
heterogeneous, absorbing, nonlinear scan.

Every page in the learning path uses the unified entry point
``kspaceFirstOrder()``. Legacy ``kspaceFirstOrder2D`` / ``3D`` helpers and
``SimulationOptions`` live only in the :doc:`migration/index`.

Install
-------

.. code-block:: bash

   pip install k-wave-python

The default solver is pure NumPy and runs on CPU. GPU and C++ backends are
covered in :doc:`execution/index`.

Learning path
-------------

Work through these sections in order. Each one assumes the previous.

1. :doc:`get_started/first_simulation` — Hello Wave. Run a first simulation
   and meet the four-object model.
2. :doc:`get_started/grid_overview`,
   :doc:`get_started/medium_overview`,
   :doc:`get_started/source_overview`,
   :doc:`get_started/sensor_overview` — how each object is built.
3. :doc:`fundamentals/index` — the numerical guardrails that decide whether
   a result is trustworthy: PPW, CFL, PML, staggered grids, smoothing,
   then absorption and dispersion.
4. :doc:`examples_guide` — physics examples, from a homogeneous pulse to
   transducers and reconstruction.
5. :doc:`execution/index` — Python vs C++, CPU vs GPU, precision, and 3-D
   memory.
6. API reference — class and function signatures.
7. :doc:`migration/index` — porting older scripts.

.. toctree::
   :maxdepth: 2
   :caption: Quickstart
   :hidden:

   get_started/first_simulation

.. toctree::
   :maxdepth: 2
   :caption: The Four Objects
   :hidden:

   get_started/grid_overview
   get_started/medium_overview
   get_started/source_overview
   get_started/sensor_overview

.. toctree::
   :maxdepth: 2
   :caption: Numerical Guardrails
   :hidden:

   fundamentals/index
   fundamentals/sampling_ppw
   fundamentals/cfl_timestep
   fundamentals/pml_fft
   fundamentals/staggered_grids
   fundamentals/staircasing_smoothing
   fundamentals/absorption_dispersion

.. toctree::
   :maxdepth: 2
   :caption: Physics Tutorials
   :hidden:

   examples_guide

.. toctree::
   :maxdepth: 2
   :caption: Execution & Scaling
   :hidden:

   execution/index

.. toctree::
   :caption: API Reference
   :titlesonly:
   :maxdepth: 3
   :hidden:

   kwave.kspaceFirstOrder
   kwave.kgrid
   kwave.kmedium
   kwave.ksource
   kwave.ksensor
   kwave.ktransducer
   kwave.reconstruction
   kwave.utils
   kwave.data
   kwave.enums
   kwave.executor
   kwave.recorder

.. toctree::
   :maxdepth: 2
   :caption: Migration Guide
   :hidden:

   migration/index
   get_started/new_api
   kwave.kspaceFirstOrder2D
   kwave.kspaceFirstOrder3D
   kwave.kWaveSimulation
   kwave.options
   kwave.kWaveSimulation_helper
   reconstruction/index
   kwave.kspaceFirstOrderAS

.. toctree::
   :maxdepth: 2
   :caption: Development
   :hidden:

   development/development_environment
   get_started/contrib

.. toctree::
   :maxdepth: 1
   :caption: License
   :hidden:

   get_started/license
