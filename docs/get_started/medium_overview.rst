Medium: material properties
===========================

``kWaveMedium`` tells the solver how fast waves travel, how dense the
material is, and whether energy is absorbed or steepens nonlinearly.

Sound speed is required. Density is required whenever the medium is
heterogeneous or you record velocity. Absorption and nonlinearity are off
until you set them.

Homogeneous medium
------------------

A scalar applies everywhere:

.. code-block:: python

   from kwave.kmedium import kWaveMedium

   water = kWaveMedium(sound_speed=1500.0, density=1000.0)

   tissue = kWaveMedium(
       sound_speed=1540.0,
       density=1000.0,
       alpha_coeff=0.75,  # [dB/(MHz^y cm)]
       alpha_power=1.5,   # y in the power law; soft tissue is near 1.1–1.5
   )

Heterogeneous medium
--------------------

Pass arrays with the same shape as the grid:

.. code-block:: python

   import numpy as np
   from kwave.kmedium import kWaveMedium

   Nx = Ny = 128
   c = 1500.0 * np.ones((Nx, Ny))
   rho = 1000.0 * np.ones((Nx, Ny))
   c[:64, :] = 1800.0     # faster layer
   rho[:, 64:] = 1200.0   # denser layer

   medium = kWaveMedium(sound_speed=c, density=rho)

Call ``kgrid.makeTime(c)`` with the full map so the time step uses
``max(c)`` and the duration uses ``min(c)``.

Impedance, reflection, refraction
---------------------------------

The characteristic impedance is :math:`Z = \rho c`. A plane wave hitting a
flat interface at normal incidence reflects with pressure coefficient

.. math::

   R = \frac{Z_2 - Z_1}{Z_2 + Z_1}

and transmits with :math:`T = 2 Z_2 / (Z_2 + Z_1)`. A change in ``c``
alone also refracts the wave (Snell's law). Heterogeneous maps in k-Wave
are how you build layers, cysts, and skull — and they are also why you
need more PPW than in water: interfaces inject high spatial frequencies.
See :ghfile:`examples/ivp_heterogeneous_medium.py`.

Absorption and dispersion
-------------------------

Soft tissue attenuates approximately as a power law
:math:`\alpha(\omega)=\alpha_0\omega^y`, with ``alpha_coeff`` =
:math:`\alpha_0` and ``alpha_power`` = :math:`y`. Causality ties that
loss to dispersion: phase speed rises with frequency for
:math:`0<y<2` (:math:`y\neq 1`), is constant at :math:`y=2`, and falls
for :math:`2<y<3`. The equations, the pulse figure, and
``alpha_mode`` are in :doc:`../fundamentals/absorption_dispersion`.

Nonlinearity
------------

``BonA`` is the nonlinearity parameter B/A (about 5 for water, 6–10 for
tissue). Finite-amplitude waves steepen and generate harmonics. Those
harmonics sit at 2f, 3f, … so the grid must resolve the highest harmonic
you care about, not just the drive frequency. See
:ghfile:`examples/na_modelling_nonlinearity.py` and
:doc:`../fundamentals/sampling_ppw`.

======================= =====================================================
Field                   Meaning
======================= =====================================================
``sound_speed``         compressional sound speed [m/s]
``density``             mass density [kg/m³]
``sound_speed_ref``     reference speed in the k-space operator (default: max)
``alpha_coeff``         power-law absorption prefactor
``alpha_power``         power-law exponent ``y``
``alpha_mode``          ``"no_absorption"``, ``"no_dispersion"``, or ``"stokes"``
``BonA``                nonlinearity parameter B/A
======================= =====================================================

Next: :doc:`source_overview`.
