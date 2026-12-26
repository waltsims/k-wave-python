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

``kspaceFirstOrder()`` warns when the CFL number exceeds the
*uncorrected* pseudospectral leapfrog bound
:math:`2 / (\pi \sqrt{d})` — about 0.64 in 1-D, 0.45 in 2-D, 0.37 in
3-D. That warning is a conservative accuracy and robustness check. It is
not the stability limit of the default k-space method.

With ``use_kspace=True`` (the default), a homogeneous lossless medium
whose reference sound speed is at least ``c_max`` is unconditionally
stable: ``check_stability`` returns infinity. The correction removes the
classic leapfrog CFL bound in that case. Stability becomes finite again
when the medium is absorbing, or when ``sound_speed_ref`` is below
``c_max``. Heterogeneous maps make the homogeneous estimate only
approximate.

Keep CFL = 0.3 anyway. A larger step can stay stable and still be
inaccurate, and ``makeTime`` uses 0.3 so a first run stays inside the
warning threshold in 1-D, 2-D, and 3-D. Turning the correction off
(``use_kspace=False``) restores the leapfrog bound and adds dispersion.

.. code-block:: python

   from kwave.kgrid import kWaveGrid
   from kwave.kmedium import kWaveMedium
   from kwave.utils.checks import check_stability

   kgrid = kWaveGrid([128, 128], [100e-6, 100e-6])
   medium = kWaveMedium(sound_speed=1500.0)
   kgrid.makeTime(medium.sound_speed)
   print(check_stability(kgrid, medium))  # inf for homogeneous lossless water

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
