PML, FFTs, and wrap-around
==========================

k-Wave computes spatial derivatives with FFTs. An FFT assumes the grid
is periodic: the sample after the last point is the first point. A wave
that leaves the right-hand edge therefore re-enters from the left. That
wrap-around is numerical, not physical. An unbounded tissue domain
should not echo from the opposite side of the array.

The perfectly matched layer (PML) is a strip of artificial absorption
around the domain. Outgoing waves enter the strip and decay before they
reach the periodic boundary.

Defaults
--------

``kspaceFirstOrder()`` uses:

* ``pml_size=20`` — 20 grid points on each side
* ``pml_alpha=2.0`` — absorption strength inside the layer
* ``pml_inside=False`` — the layer is *padded outside* your grid

.. code-block:: python

   sensor_data = kspaceFirstOrder(kgrid, medium, source, sensor)  # defaults

   sensor_data = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       pml_size="auto",     # pick a size that keeps FFT lengths smooth
       pml_alpha=2.0,
       pml_inside=False,
   )

With ``pml_inside=False`` the solver expands the grid by ``2 * pml_size``
along each axis, runs, and crops full-grid outputs back to the size you
asked for. Your 128 × 128 masks stay 128 × 128. Sensors on the domain
edge are outside the absorber.

With ``pml_inside=True`` the outer ``pml_size`` points of *your* grid
are the absorber. That saves memory, but those points are no longer
physical, and a sensor placed there records a damped field. Several
MATLAB-ported examples use ``pml_inside=True`` to match the original
grid sizes; new code should keep the default.

Wrap-around, visible
--------------------

Set the PML absorption to zero and the layer becomes a silent pad. Waves
cross it and reappear on the opposite side:

.. code-block:: python

   sensor_data = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       pml_alpha=0.0,   # no absorption — wrap-around is obvious
       quiet=True,
   )

:ghfile:`examples/na_controlling_the_PML.py` walks through four
settings: zero absorption, absorption too high (reflections off the
layer), a layer that is too thin, and the layer placed outside the
domain.

How thick, how strong
---------------------

* Too thin: residual wrap-around, especially at low frequency (long
  wavelengths need more points to die).
* ``pml_alpha`` too high: the impedance jump at the inner edge of the
  layer reflects energy back into the domain.
* ``pml_size="auto"`` searches nearby thicknesses so the *expanded*
  grid has small prime factors. FFTs of length 128, 192, 256, … are
  faster than FFTs of a nearby prime length.

``pml_size`` must satisfy ``2 * pml_size < N`` on every axis. A 32-point
grid cannot host the default layer of 20.

Periodicity still matters
-------------------------

Even with a healthy PML, remember the FFT's other consequences:

* The computational domain is a torus. The PML is what makes it *look*
  unbounded.
* Grid sizes with large prime factors make every time step slower.
* Heterogeneous maps are expanded by edge-extension when the PML is
  outside, so the material at the boundary continues into the pad.

If late-time traces show a copy of the source arriving from the wrong
direction, suspect wrap-around before you suspect the physics.
