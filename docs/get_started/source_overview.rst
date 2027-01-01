Source: injecting energy
========================

``kSource`` is how a wave starts. There are two families, and they pose
different numerical problems.

Initial pressure (``p0``)
-------------------------

``p0`` is a pressure field present at ``t = 0``. The medium is otherwise at
rest. This is the photoacoustic initial-value problem: optical absorption
creates a pressure map, then the ultrasound propagates.

.. code-block:: python

   import numpy as np
   from kwave.ksource import kSource

   source = kSource()
   source.p0 = np.zeros((128, 128))
   source.p0[64, 64] = 1.0e4  # 10 kPa at one pixel — see smoothing below

``p0`` must match the grid shape. Sharp edges and single-pixel spikes
excite spatial frequencies the grid cannot carry. In 2-D and 3-D,
``kspaceFirstOrder()`` smooths ``p0`` by default (``smooth_p0=True``).
1-D runs skip that automatic window; smooth ``p0`` yourself. See
:doc:`../fundamentals/staircasing_smoothing`.

Time-varying pressure
---------------------

A transducer is a mask plus a time series. ``p_mask`` marks the driven
grid points; ``p`` is the drive.

.. code-block:: python

   import numpy as np
   from kwave.kgrid import kWaveGrid
   from kwave.kmedium import kWaveMedium
   from kwave.ksource import kSource
   from kwave.utils.filters import filter_time_series
   from kwave.utils.signals import tone_burst

   kgrid = kWaveGrid([128, 128], [100e-6, 100e-6])
   medium = kWaveMedium(sound_speed=1500.0, density=1000.0)
   kgrid.makeTime(medium.sound_speed)

   source = kSource()
   p_mask = np.zeros((128, 128))
   p_mask[20, 54:74] = 1.0          # 20-pixel line source
   source.p_mask = p_mask

   source_freq = 1.0e6              # [Hz]
   n_points = int(np.count_nonzero(p_mask))
   burst = tone_burst(1.0 / kgrid.dt, source_freq, num_cycles=4, signal_length=int(kgrid.Nt))

   # Drop frequencies the grid cannot support (default: 3 PPW).
   # filter_time_series expects a single time series; broadcast afterwards.
   burst = filter_time_series(kgrid, medium, burst)
   source.p = np.repeat(burst, n_points, axis=0)  # (n_source, Nt)

A 1-D signal of length ``Nt`` (or shape ``(1, Nt)``) is broadcast to every
masked point. Per-element drives — steering delays, apodisation — need
shape ``(n_source, Nt)``, with source points in C-order of the mask.

``tone_burst`` returns shape ``(1, n_samples)``. ``signal_length=int(kgrid.Nt)``
zero-pads it to the simulation length.

Velocity sources
----------------

``ux``, ``uy``, ``uz`` with ``u_mask`` inject particle velocity. Use
velocity when you are modelling a moving surface rather than a volume
injection. See :ghfile:`examples/tvsp_homogeneous_medium_dipole.py`.

.. _source-both-ways:

Why a pulse travels both ways
-----------------------------

A pressure source, whether ``p0`` or additive ``p``, has no preferred
direction [1]_ (Sec. 2.2). In 1-D an initial pressure with the medium at
rest splits into two half-amplitude pulses travelling opposite ways
(d'Alembert). In 2-D and 3-D the same source radiates as a ring or a
sphere. A point velocity source is a dipole: it has a direction, and
still sends waves both ways [1]_ (Sec. 2.2, Sec. 3.4). For a one-way
wave, drive two pressure points delayed by the travel time between them
so the backward pulses cancel. A line of ``ux`` is the usual transducer
drive; it launches along its normal and still radiates to both sides.

Additive vs Dirichlet
---------------------

The default mode is additive: the source term is added to the discrete
equation of motion. ``p_mode = "dirichlet"`` (or ``u_mode = "dirichlet"``)
enforces the value on the mask instead. Time-reversal reconstruction uses
Dirichlet pressure on the sensor mask.

.. code-block:: python

   source.p_mode = "dirichlet"

Stress sources (``sxx``, …) belong to the elastic solver and are not
implemented.

Filter the drive
----------------

A sinusoid that starts or stops abruptly, or a frequency above the grid
limit, aliases. Two cheap protections:

* taper the burst (``tone_burst`` already applies a Gaussian envelope)
* run ``filter_time_series`` on a single time series, then broadcast
  (a multi-row ``source.p`` raises ``TypeError``)

See :ghfile:`examples/na_filtering_part_3.py`.

.. [1] B. Treeby, B. T. Cox, J. Jaros, *k-Wave User Manual*, v1.1 (2016),
   Sec. 2.2 and Sec. 3.4.
   https://www.k-wave.org/manual/k-wave_user_manual_1.1.pdf

Next: :doc:`sensor_overview`.
