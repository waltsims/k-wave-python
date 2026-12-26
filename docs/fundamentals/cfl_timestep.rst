CFL stability and the time step
===============================

Space is sampled by ``dx``. Time is sampled by ``dt``. The two are
coupled: a wave must not jump too far in one step, or the discrete
scheme becomes unstable and the field blows up.

The Courant–Friedrichs–Lewy (CFL) number is

.. math::

   \mathrm{CFL} = \frac{c_\mathrm{max}\,\Delta t}{\min(\Delta x)}

so the time step implied by a chosen CFL is

.. math::

   \Delta t = \mathrm{CFL}\,\frac{\min(\Delta x)}{c_\mathrm{max}}

``kWaveGrid.makeTime`` uses this with a default CFL of **0.3**:

.. code-block:: python

   kgrid.makeTime(medium.sound_speed)                 # CFL = 0.3
   kgrid.makeTime(medium.sound_speed, cfl=0.1)        # smaller dt, more steps
   kgrid.makeTime(c_map, t_end=40e-6)                 # heterogeneous map, fixed duration

Pass the full sound-speed array for a heterogeneous medium. ``makeTime``
takes ``c_max`` for ``dt`` and ``c_min`` for the default duration (the
time to cross the grid diagonal at the slowest speed).

You can also set the axis by hand when a protocol needs a specific
``dt``:

.. code-block:: python

   kgrid.setTime(Nt=2048, dt=10e-9)

``kspaceFirstOrder()`` refuses to run while ``dt`` or ``Nt`` is still
``"auto"``.

Why 0.3
-------

A leapfrog / k-space scheme is stable only below a CFL limit. For the
pseudospectral first-order method the practical bound is about
:math:`2 / (\pi \sqrt{d})` in ``d`` dimensions — roughly 0.64 in 1-D,
0.45 in 2-D, 0.37 in 3-D. The solver warns if your ``dt`` exceeds that
bound. The default 0.3 sits under all three, with margin for
heterogeneous ``c``.

The k-space correction (``use_kspace=True``, the default) compensates
the leading time-stepping error of the finite-difference step. It does
**not** repeal the CFL limit. Turning it off (``use_kspace=False``)
makes the scheme more dispersive; keep it on unless you are reproducing
a reference that disabled it.

Smaller CFL is safer and more expensive. Halving CFL doubles ``Nt`` for
the same physical duration. If a run is unstable, first check that
``makeTime`` saw the true ``c_max``, then lower CFL.

Duration
--------

Default ``t_end`` is the diagonal travel time. That is enough for a
pulse to leave the domain, not always enough for multiple reflections
or a long tone burst. Set ``t_end`` explicitly when the experiment has
a known listening window:

.. code-block:: python

   kgrid.makeTime(medium.sound_speed, t_end=25e-6)

``kgrid.t_array`` has shape ``(1, Nt)``. Index it as
``np.squeeze(kgrid.t_array)`` when plotting.

Checklist
---------

* ``makeTime`` or ``setTime`` before every ``kspaceFirstOrder()`` call
* ``c_max`` from the heterogeneous map, not from the background
* CFL ≤ 0.3 unless you have a reason and have checked the warning
* ``t_end`` long enough for the last echo you intend to record
