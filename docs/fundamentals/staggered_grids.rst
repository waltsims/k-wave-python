Staggered and non-staggered grids
=================================

Pressure and particle velocity are not stored at the same place. In the
first-order wave equation, the pressure gradient drives velocity, and
the velocity divergence drives pressure. Evaluating those derivatives
between neighbouring samples — a staggered grid — is more accurate than
evaluating them on a single collocated mesh.

k-Wave therefore stores:

* pressure ``p`` and density on the regular grid
* velocity ``ux`` half a pixel forward in ``x``
* velocity ``uy`` half a pixel forward in ``y``
* velocity ``uz`` half a pixel forward in ``z``

The default is ``use_sg=True``. Leave it on.

.. code-block:: python

   sensor_data = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       use_sg=True,   # default
   )

What the sensor returns
-----------------------

On the Python backend the names are explicit:

* ``record=["u"]`` stores **non-staggered** velocity under ``"ux"``,
  ``"uy"``, ``"uz"`` (MATLAB's ``u_non_staggered``)
* ``record=["u_staggered"]`` stores the native staggered field under
  ``"ux_staggered"``, …

Both are recorded at time ``t - dt/2``, because velocity is staggered
in time as well as in space (a leapfrog layout). Pressure is stored on
the integer steps.

If you compare a Python-backend velocity trace with a MATLAB ``sensor.ux``
trace, check which grid each one is on. Mixing them produces a half-pixel
shift that looks like a timing error.

When staggering matters
-----------------------

* Heterogeneous density: the staggered scheme places the density
  average on the faces where velocity lives. ``use_sg=False`` is a
  different (and usually worse) discretisation, not a cosmetic flag.
* Velocity sources and intensity: ``I = p u`` needs ``p`` and ``u`` at
  the same location. The solver interpolates for intensity; do not
  interpolate by hand unless you know which grid you started from.
* The PML profile itself is evaluated on the staggered or regular grid
  according to ``use_sg``.

``use_sg=False`` exists for compatibility with older references. New
simulations should keep the staggered grid.
