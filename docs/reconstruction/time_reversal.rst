Time Reversal Reconstruction
============================

The :class:`~kwave.reconstruction.time_reversal.TimeReversal` class
reconstructs an initial pressure distribution from recorded sensor data.

.. note::

   ``TimeReversal.__call__`` still takes a legacy simulation function
   (``kspaceFirstOrder2D`` / ``3D``) plus ``SimulationOptions`` and
   ``SimulationExecutionOptions``. A unified ``kspaceFirstOrder()``
   interface is follow-up work. New forward simulations should still use
   :func:`~kwave.kspaceFirstOrder.kspaceFirstOrder`; only the
   reconstruction call is legacy.

Class documentation
-------------------

.. autoclass:: kwave.reconstruction.time_reversal.TimeReversal
   :members:
   :undoc-members:
   :show-inheritance:

Notes
-----

* The compensation factor (default 2.0) accounts for recording over a
  half-plane or line rather than a closed surface.
* ``kgrid.t_array`` must be set explicitly (``makeTime`` or ``setTime``).
* The sensor mask must be binary and match the grid shape.
* ``sensor.time_reversal_boundary_data`` is deprecated; store the
  recorded pressure on the sensor and pass it through ``TimeReversal``.
