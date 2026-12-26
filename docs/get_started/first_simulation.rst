Hello Wave
==========

This page runs one complete simulation. By the end you will have a pressure
field, a sensor trace, and the four-object model that every later page uses.

The four objects
----------------

Every ``kspaceFirstOrder()`` call takes the same four arguments:

1. ``kWaveGrid`` — where and when the field is computed
2. ``kWaveMedium`` — sound speed, density, and optional absorption or nonlinearity
3. ``kSource`` — how acoustic energy enters the domain
4. ``kSensor`` — where the field is recorded

The solver is always::

   sensor_data = kspaceFirstOrder(kgrid, medium, source, sensor)

Safe defaults (Python backend, CPU, PML outside the user grid, staggered
velocity, smoothed initial pressure) apply unless you override them.

A first simulation
------------------

Copy this script and run it. It launches a 10 kPa disc of initial pressure
in water and records the expanding wave on a line through the origin.

.. code-block:: python

   import numpy as np

   from kwave.kgrid import kWaveGrid
   from kwave.kmedium import kWaveMedium
   from kwave.ksensor import kSensor
   from kwave.ksource import kSource
   from kwave.kspaceFirstOrder import kspaceFirstOrder

   # 1. Grid: 12.8 mm × 12.8 mm, 100 µm spacing
   Nx = Ny = 128
   dx = dy = 100e-6  # [m]
   kgrid = kWaveGrid([Nx, Ny], [dx, dy])

   # 2. Medium: water
   medium = kWaveMedium(sound_speed=1500.0, density=1000.0)

   # Time axis from the CFL condition (default CFL = 0.3)
   kgrid.makeTime(medium.sound_speed)

   # 3. Source: 2 mm disc of initial pressure at the origin
   source = kSource()
   X, Y = np.meshgrid(kgrid.x_vec.ravel(), kgrid.y_vec.ravel(), indexing="ij")
   source.p0 = np.where(X**2 + Y**2 <= (2e-3) ** 2, 1.0e4, 0.0)

   # 4. Sensor: line along x at y = 0 (array axis 0 is x, axis 1 is y)
   sensor_mask = np.zeros((Nx, Ny), dtype=bool)
   sensor_mask[:, Ny // 2] = True
   sensor = kSensor(mask=sensor_mask)

   # Unified solver. Defaults: backend="python", device="cpu", pml_inside=False
   sensor_data = kspaceFirstOrder(kgrid, medium, source, sensor, quiet=True)

   print(sensor_data["p"].shape)        # (128, Nt)  — line sensor vs time
   print(sensor_data["p_final"].shape)  # (128, 128) — pressure at the last step

``makeTime`` is required. ``kspaceFirstOrder()`` does not invent ``dt`` or
``Nt`` for you. With the default CFL of 0.3, a 100 µm grid in water gives
``dt = 20 ns``. ``Nt`` is chosen so a wave can cross the grid diagonal.

What the numbers mean
---------------------

* ``source.p0`` is an *initial condition*, not a continuous drive. At
  ``t = 0`` the disc is at rest; the pressure then splits into outgoing
  waves. Photoacoustic imaging starts this way.
* Sound speed 1500 m/s and 100 µm spacing support about 5 MHz at 3 points
  per wavelength. The disc is spatially smooth enough for that grid. See
  :doc:`../fundamentals/sampling_ppw`.
* By default the PML sits *outside* the 128 × 128 domain, so the sensor
  line can run to the edge without sitting inside the absorber. See
  :doc:`../fundamentals/pml_fft`.

Plot the result
---------------

.. code-block:: python

   import matplotlib.pyplot as plt

   t_us = np.squeeze(kgrid.t_array) * 1e6
   x_mm = kgrid.x_vec.ravel() * 1e3
   y_mm = kgrid.y_vec.ravel() * 1e3

   fig, axes = plt.subplots(1, 2, figsize=(10, 4))

   # p_final is (Nx, Ny): rows are x, columns are y
   axes[0].imshow(
       sensor_data["p_final"],
       extent=[y_mm[0], y_mm[-1], x_mm[-1], x_mm[0]],
       cmap="RdBu_r",
   )
   axes[0].set_xlabel("y [mm]")
   axes[0].set_ylabel("x [mm]")
   axes[0].set_title("Pressure at the last time step")

   # Line sensor points follow x at fixed y; rows of p are C-order of the mask
   axes[1].imshow(
       sensor_data["p"],
       aspect="auto",
       extent=[t_us[0], t_us[-1], x_mm[-1], x_mm[0]],
       cmap="RdBu_r",
   )
   axes[1].set_xlabel("Time [µs]")
   axes[1].set_ylabel("x [mm]")
   axes[1].set_title("Line sensor")

   fig.tight_layout()
   plt.show()

The disc sits on the origin, so the centre of the line sensor starts at
10 kPa. You should then see a circular wavefront leaving the origin.
On the line sensor the same event appears as a pair of arrival bands
that move toward the ends of the line. By the last time step the wave
has entered the PML, and ``p_final`` is a small residual.

Next
----

* :doc:`grid_overview` — choosing ``Nx``, ``dx``, and the time axis
* :doc:`../fundamentals/index` — PPW, CFL, PML, staggered grids, smoothing
* :doc:`../examples_guide` — heterogeneous media, sources that vary in time,
  transducers, reconstruction
