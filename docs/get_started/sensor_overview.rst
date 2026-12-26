Sensor: recording the field
===========================

``kSensor`` chooses *where* to record and *what* to record. The solver
returns a dict. Time series are shaped ``(n_sensor, Nt)`` with sensor
points in C-flattened order of the mask.

Binary masks
------------

A binary mask is a grid-shaped array, true (or 1) at recording points:

.. code-block:: python

   import numpy as np
   from kwave.ksensor import kSensor

   sensor_mask = np.zeros((128, 128), dtype=bool)
   sensor_mask[:, 64] = True          # vertical line
   sensor = kSensor(mask=sensor_mask)

``sensor=None`` records the whole grid.

Cartesian points
----------------

Off-grid receivers are given as coordinates in metres, shape
``(ndim, n_points)`` — the same layout ``make_cart_circle`` returns:

.. code-block:: python

   import numpy as np
   from kwave.ksensor import kSensor
   from kwave.utils.mapgen import make_cart_circle

   sensor_points = make_cart_circle(radius=4e-3, num_points=50)  # (2, 50)
   # or: sensor_points = np.array([[x1, x2, ...], [y1, y2, ...]])
   sensor = kSensor(mask=sensor_points)

The Python backend interpolates Cartesian *sensor* masks; the C++ backend
snaps them to the nearest binary grid. Both backends require binary,
grid-shaped *source* masks (``p_mask``, ``u_mask``). Cartesian source
masks are not supported: the Python solver flattens ``p_mask`` as a
binary grid array, and the default outside PML pads that array as if it
were a field on the grid.

What to record
--------------

If ``record`` is omitted, the Python backend stores pressure time series
and the final pressure field (``"p"`` and ``"p_final"``).

.. code-block:: python

   sensor = kSensor(mask=sensor_mask, record=["p"])
   sensor = kSensor(mask=sensor_mask, record=["p", "p_final", "p_max", "u"])

Useful fields:

* ``"p"`` — pressure vs time
* ``"p_final"``, ``"p_max"``, ``"p_rms"`` — snapshots and aggregates
* ``"u"`` — particle velocity (``ux``, ``uy``, ``uz``)
* ``"I"`` — acoustic intensity

On the Python backend, ``"u"`` is the *non-staggered* velocity (MATLAB
``u_non_staggered``). The staggered field is ``"u_staggered"``. Both are
stored at time ``t - dt/2``. See :doc:`../fundamentals/staggered_grids`.

Full-grid movies
----------------

Record everywhere, then reshape:

.. code-block:: python

   from kwave.ksensor import kSensor
   from kwave.kspaceFirstOrder import kspaceFirstOrder, reshape_to_grid

   sensor = kSensor(mask=np.ones((128, 128), dtype=bool), record=["p"])
   sensor_data = kspaceFirstOrder(kgrid, medium, source, sensor, quiet=True)
   p_movie = reshape_to_grid(sensor_data["p"], (128, 128))  # (Nx, Ny, Nt)

Finite aperture
---------------

A real hydrophone is not a point. On the unified solver the reliable
model is geometric: place several binary sensor points across the
element and average the traces. Spatial averaging is what makes a large
detector deaf to waves arriving along its face.

* :ghfile:`examples/sd_directivity_modelling_2D.py`
* :ghfile:`examples/sd_focussed_detector_2D.py`

``sensor.frequency_response`` and ``sensor.directivity`` exist on
``kSensor`` for the legacy ``kWaveSimulation`` path. The unified
``kspaceFirstOrder()`` backends record the field at the mask points;
they do not apply those two filters.

Keep sensors out of the PML when ``pml_inside=True``. With the default
``pml_inside=False`` the absorber is padded outside your grid, so a mask
that touches the domain edge is fine.

Next: :doc:`../fundamentals/index`.
