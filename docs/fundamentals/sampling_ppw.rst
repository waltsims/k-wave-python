Spatial sampling: PPW and ``f_max``
===================================

A wave of frequency ``f`` in a medium of sound speed ``c`` has wavelength
:math:`\lambda = c / f`. The grid samples that wavelength with

.. math::

   \mathrm{PPW} = \frac{\lambda}{\Delta x} = \frac{c}{f\,\Delta x}

points. Two points per wavelength is the Nyquist limit: the discrete grid
can represent the oscillation, but the wave is barely resolved and
dispersion error is large. k-Wave's practical floor is **3 PPW**. For
heterogeneous media, sharp sources, or nonlinear harmonic generation,
use **6–15 PPW** or more.

The same relation, solved for frequency, is the highest frequency the
grid supports at a chosen PPW:

.. math::

   f_\mathrm{max} = \frac{c}{\mathrm{PPW}\,\Delta x}

Worked numbers
--------------

Water, ``c = 1500 m/s``:

.. list-table::
   :header-rows: 1
   :widths: 15 20 25 25

   * - ``dx``
     - Nyquist
     - 3 PPW ``f_max``
     - 6 PPW ``f_max``
   * - 200 µm
     - 3.75 MHz
     - 2.5 MHz
     - 1.25 MHz
   * - 100 µm
     - 7.5 MHz
     - 5.0 MHz
     - 2.5 MHz
   * - 50 µm
     - 15 MHz
     - 10 MHz
     - 5.0 MHz

Hello Wave uses 100 µm, so a 1 MHz burst sits at 15 PPW — comfortable.
The same grid asked to carry 8 MHz is below 2 PPW and will alias.

Choosing ``dx`` from a target frequency
---------------------------------------

.. code-block:: python

   c = 1540.0          # tissue [m/s]
   f_max = 5.0e6       # highest frequency of interest [Hz]
   ppw = 6             # design PPW
   dx = c / (ppw * f_max)
   print(dx)           # 5.13e-5 m  →  about 51 µm

Then pick ``Nx`` so the domain is large enough for the anatomy plus any
standoff, and call ``kgrid.makeTime``. Memory scales as ``Nx * Ny * Nz``,
so PPW is never free: doubling PPW in 3-D multiplies memory by eight.

Heterogeneous media
-------------------

PPW is local. In a map where ``c`` ranges from 1500 to 3000 m/s, the
*slow* regions have the shortest wavelength at a given frequency. Design
``dx`` from ``c_min``, not from the mean.

Nonlinearity makes this worse. A 1 MHz drive with B/A > 0 produces 2 MHz,
3 MHz, … harmonics. The grid must resolve the highest harmonic that
still has appreciable amplitude.

Filtering unsupported frequencies
---------------------------------

If a source signal contains energy above ``f_max``, that energy aliases
onto lower frequencies and contaminates the whole field.
``filter_time_series`` low-passes one time series at a PPW cutoff
(default 3). It accepts a single row or column, typically the
``(1, Nt)`` array returned by ``tone_burst``. A multi-row drive such as
``(n_source, Nt)`` raises ``TypeError``. Filter first, then broadcast:

.. code-block:: python

   from kwave.kgrid import kWaveGrid
   from kwave.kmedium import kWaveMedium
   from kwave.utils.filters import filter_time_series
   from kwave.utils.signals import tone_burst

   kgrid = kWaveGrid([128, 128], [100e-6, 100e-6])
   medium = kWaveMedium(sound_speed=1500.0)
   kgrid.makeTime(medium.sound_speed)

   burst = tone_burst(1.0 / kgrid.dt, 1.0e6, num_cycles=4, signal_length=int(kgrid.Nt))
   burst = filter_time_series(kgrid, medium, burst)  # ppw=3; shape (1, Nt)
   source_p = burst  # broadcast to every point in p_mask

   # Per-element drives: filter each row, then stack
   # rows = [filter_time_series(kgrid, medium, row) for row in drive]
   # source_p = np.vstack(rows)

See :ghfile:`examples/na_filtering_part_1.py` for an unfiltered impulse,
and :doc:`staircasing_smoothing` for the spatial counterpart.

Rule of thumb
-------------

* Start at 3 PPW for a first look in a homogeneous medium.
* Raise to ≥ 6 PPW before quoting amplitudes, arrival times, or images.
* Recompute ``f_max`` whenever you change ``dx`` or ``c``.
* If the source spectrum exceeds ``f_max``, filter it or refine the grid.
