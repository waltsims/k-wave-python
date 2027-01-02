Grid: space and time
====================

``kWaveGrid`` is the computational domain. It stores the number of points
``N``, the spacing ``dx``, and the time axis. Dimensionality is inferred
from ``N``: one value is 1-D, two values are 2-D, three values are 3-D.

.. code-block:: python

   from kwave.kgrid import kWaveGrid

   kgrid = kWaveGrid([128, 128], [100e-6, 100e-6])  # 2-D, 12.8 mm square
   # kWaveGrid([256], [50e-6])                      # 1-D
   # kWaveGrid([64, 64, 64], [0.2e-3, 0.2e-3, 0.2e-3])  # 3-D

Coordinates are centred on the origin. ``kgrid.x_vec`` is an ``Nx × 1``
vector of x positions in metres; ``kgrid.x`` is the full mesh.

Choosing the spacing
--------------------

The grid must resolve the shortest wavelength you care about,
:math:`\lambda = c / f`. Points per wavelength (PPW) is

.. math::

   \mathrm{PPW} = \frac{c}{f\,\Delta x}

Two PPW is the Nyquist limit. k-Wave is usable from about 3 PPW; 6–15 PPW
is the usual range for heterogeneous or nonlinear problems. Rearranged,
the highest frequency a grid supports at a chosen PPW is

.. math::

   f_\mathrm{max} = \frac{c}{\mathrm{PPW}\,\Delta x}

On the Hello Wave grid (``c = 1500 m/s``, ``dx = 100 µm``) that is 5 MHz
at 3 PPW. Full discussion: :doc:`../fundamentals/sampling_ppw`.

Choosing the time axis
----------------------

``kspaceFirstOrder()`` requires ``Nt`` and ``dt`` to be set first.

.. code-block:: python

   kgrid.makeTime(medium.sound_speed)          # CFL = 0.3, t_end = diagonal / c_min
   # kgrid.makeTime(medium.sound_speed, cfl=0.2, t_end=20e-6)
   # kgrid.setTime(Nt=1000, dt=20e-9)           # explicit override

``makeTime`` sets

.. math::

   \Delta t = \mathrm{CFL}\,\frac{\min(\Delta x)}{c_\mathrm{max}}

and chooses ``Nt`` so a wave can travel the grid diagonal at the *slowest*
sound speed. Pass the full sound-speed map for a heterogeneous medium so
``c_max`` and ``c_min`` are correct. Details:
:doc:`../fundamentals/cfl_timestep`.

Useful attributes
-----------------

======================= =====================================================
Attribute               Meaning
======================= =====================================================
``kgrid.N``             points per axis
``kgrid.dx``, ``dy``    spacing [m]
``kgrid.dt``, ``Nt``    time step [s] and number of steps
``kgrid.t_array``       time vector, shape ``(1, Nt)``
``kgrid.x_vec``         x coordinates [m]
``kgrid.k``             scalar wavenumber on the grid
======================= =====================================================

FFT size and the PML
--------------------

Spatial derivatives are FFTs, so the grid is periodic: a wave that leaves
the left edge re-enters on the right unless a perfectly matched layer
absorbs it. By default ``kspaceFirstOrder()`` pads the grid so that layer
sits outside your domain. Prefer grid sizes whose largest prime factor is
small (powers of two, or products of 2, 3, 5) — FFTs are faster there.
``pml_size="auto"`` searches nearby sizes for that property. See
:doc:`../fundamentals/pml_fft`.

Next: :doc:`medium_overview`.
