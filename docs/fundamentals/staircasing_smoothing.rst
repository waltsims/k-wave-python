Staircasing and smoothing
=========================

A Cartesian grid can only paint shapes with pixels. A circle becomes a
staircase. A one-pixel source becomes a spatial delta. Both inject
spatial frequencies above the grid's PPW limit, and those frequencies
alias into the propagating field as ripples, ringing, and wrong
amplitudes.

Two operations fight that: spatial smoothing of ``p0``, and temporal
filtering of a time-varying drive.

Initial pressure
----------------

In 2-D and 3-D, ``kspaceFirstOrder()`` smooths ``p0`` by default
(``smooth_p0=True``) with a Blackman window, restoring the original
peak. That is the right default for discs, vessel maps, and
photoacoustic images loaded from pixels.

**1-D is the exception.** The unified entry point applies that window
only when ``kgrid.dim >= 2``. A 1-D delta or step in ``p0`` is left
untouched unless you smooth it yourself.

.. code-block:: python

   sensor_data = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       smooth_p0=True,   # default; no-op in 1-D
   )

   # 1-D: smooth by hand before the solve
   import numpy as np
   from kwave.utils.filters import smooth

   source.p0 = np.asarray(smooth(source.p0, restore_max=True)).reshape(-1)

Turn it off only when the initial field is already band-limited, or
when you are matching a reference that disabled smoothing:

.. code-block:: python

   sensor_data = kspaceFirstOrder(
       kgrid, medium, source, sensor,
       smooth_p0=False,
   )

You can also smooth by hand, for example before building a sensor
overlay figure:

.. code-block:: python

   from kwave.utils.filters import smooth

   source.p0 = smooth(source.p0, restore_max=True)

``smooth`` works in 1-D, 2-D, and 3-D. ``restore_max=True`` keeps the
peak pressure so smoothing does not silently rescale the source.

Binary masks
------------

``make_disc`` and hand-drawn transducer masks are binary. The staircase
is the boundary. Options, from cheapest to most faithful:

* smooth the mask or the ``p0`` it produces
* refine ``dx`` so the staircase is a smaller fraction of a wavelength
* use a Cartesian (off-grid) sensor when you care about receive
  geometry more than transmit staircasing

A disc of radius 8 pixels on a 3 PPW grid is a coarse circle. If the
wavefront shape matters, raise PPW rather than hoping the PML will hide
the ripples.

Time-varying sources
--------------------

``smooth_p0`` does nothing to ``source.p``. A drive can still alias in
*time*: a rectangular burst, a truncated sinusoid, or a frequency above
``f_max``. Taper the burst and filter the series:

.. code-block:: python

   from kwave.utils.filters import filter_time_series
   from kwave.utils.signals import tone_burst

   burst = tone_burst(1.0 / kgrid.dt, 1.0e6, num_cycles=4, signal_length=int(kgrid.Nt))
   source.p = filter_time_series(kgrid, medium, burst)  # one series; broadcast if needed

:ghfile:`examples/na_source_smoothing.py` and
:ghfile:`examples/na_filtering_part_2.py` show the artefacts with the
filters off.

What smoothing does not fix
---------------------------

Smoothing is a band-limit, not a substitute for PPW. If the physics you
care about lives above ``f_max``, the honest fix is a finer grid.
Smoothing a 10 MHz source onto a 3 MHz grid produces a clean 3 MHz
simulation of the wrong experiment.
