Core Concepts and Numerical Guardrails
======================================

A k-Wave run can finish and still be wrong. The plots look smooth, the
sensor traces look physical, and the error is a sampling, stability, or
boundary artefact. These pages are the checks to make *before* you trust
a result.

Read them in order. Each one is short, and each one maps onto a keyword
or a grid choice you already met in the Quickstart.

1. :doc:`sampling_ppw` — points per wavelength and the highest frequency
   the grid can carry
2. :doc:`cfl_timestep` — CFL, ``dt``, and why ``makeTime`` exists
3. :doc:`pml_fft` — FFT periodicity, wrap-around, and the PML
4. :doc:`staggered_grids` — why velocity lives half a pixel away from
   pressure
5. :doc:`staircasing_smoothing` — jagged edges, ``smooth_p0``, and
   filtered drives

The four objects still describe the physics. These guardrails describe
the discretisation. Change ``dx``, ``dt``, or the PML, and you change
the numerical experiment even if the medium and source stay the same.

Physics, in ladder order
------------------------

After the homogeneous pulse, the medium starts to matter. Heterogeneous
impedance is on :doc:`../get_started/medium_overview`. Absorption comes
next, then nonlinearity.

6. :doc:`absorption_dispersion` — power-law loss, dispersion, and the
   fractional-Laplacian terms
