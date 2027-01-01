Physics Tutorials
=================

These examples climb a physics ladder. Each one is a runnable script
that uses ``kspaceFirstOrder()``. Start at the top; later examples
assume the four-object model and the numerical guardrails.

Run any example from the repository root:

.. code-block:: bash

   uv run examples/ivp_homogeneous_medium.py

No GPU is required. Set ``KWAVE_FORCE_CPU=1`` to skip a GPU even when
one is present.

1. Homogeneous linear waves
---------------------------

Initial pressure in a uniform medium, then a time-varying point source.

* :ghfile:`Homogeneous medium <examples/ivp_homogeneous_medium.py>` —
  two discs, circular sensor, light absorption
* :ghfile:`1-D simulation <examples/ivp_1D_simulation.py>` —
  reflections on a line
* :ghfile:`Binary sensor mask <examples/ivp_binary_sensor_mask.py>` —
  arc-shaped binary sensor
* :ghfile:`Particle velocity <examples/ivp_recording_particle_velocity.py>` —
  record ``ux``, ``uy`` with pressure
* :ghfile:`Monopole source <examples/tvsp_homogeneous_medium_monopole.py>` —
  time-varying pressure at one point
* :ghfile:`Dipole source <examples/tvsp_homogeneous_medium_dipole.py>` —
  velocity source
* :ghfile:`Photoacoustic waveforms <examples/ivp_photoacoustic_waveforms.py>` —
  1-D / 2-D / 3-D spreading from the same initial pressure
* :ghfile:`Loading an image <examples/ivp_loading_external_image.py>` —
  image as ``p0``

2. Heterogeneous media
----------------------

Sound speed and density vary in space. Impedance jumps reflect; sound-speed
jumps refract.

* :ghfile:`Heterogeneous medium <examples/ivp_heterogeneous_medium.py>` —
  layered ``c`` and ``ρ``
* :ghfile:`Snell's law <examples/tvsp_snells_law.py>` —
  refraction of a steered beam at a plane interface

3. Absorption, dispersion, nonlinearity
---------------------------------------

* :doc:`fundamentals/absorption_dispersion` — power-law loss, dispersion,
  and a pulse recorded at four depths
* Homogeneous and monopole examples above already set ``alpha_coeff``
  and ``alpha_power``
* :ghfile:`Modelling nonlinearity <examples/na_modelling_nonlinearity.py>` —
  B/A, harmonic generation, high PPW

4. Transducers and sensing
--------------------------

* :ghfile:`Steering a linear array <examples/tvsp_steering_linear_array.py>` —
  per-element delays
* :ghfile:`Directivity 2-D <examples/sd_directivity_modelling_2D.py>` —
  finite sensor size
* :ghfile:`Directivity 3-D <examples/sd_directivity_modelling_3D.py>`
* :ghfile:`Focused detector 2-D <examples/sd_focussed_detector_2D.py>`
* :ghfile:`Focused detector 3-D <examples/sd_focussed_detector_3D.py>`
* :ghfile:`Directional array elements <examples/sd_directional_array_elements.py>`
* :ghfile:`3-D IVP <examples/ivp_3D_simulation.py>` —
  extending a heterogeneous initial-value problem to 3-D
* :ghfile:`3-D time-varying source <examples/tvsp_3D_simulation.py>`
* :ghfile:`Doppler effect <examples/tvsp_doppler_effect.py>` —
  moving source

5. Reconstruction
-----------------

Forward data for photoacoustic reconstruction. FFT inversion itself is
post-processing; these scripts record the sensor traces the inversion
needs.

* :ghfile:`2-D line sensor <examples/pr_2D_FFT_line_sensor.py>`
* :ghfile:`3-D planar sensor <examples/pr_3D_FFT_planar_sensor.py>`
* :ghfile:`2-D circular sensor <examples/pr_2D_circular_sensor.py>` —
  time-reversal reconstruction from a circular sensor

Numerical examples
------------------

These sit beside the physics ladder. They are the worked versions of
the guardrail pages.

* :ghfile:`Controlling the PML <examples/na_controlling_the_PML.py>` —
  :doc:`fundamentals/pml_fft`
* :ghfile:`Source smoothing <examples/na_source_smoothing.py>` —
  :doc:`fundamentals/staircasing_smoothing`
* :ghfile:`Filtering, part 1 <examples/na_filtering_part_1.py>` —
  unfiltered impulse
* :ghfile:`Filtering, part 2 <examples/na_filtering_part_2.py>` —
  spatial smoothing
* :ghfile:`Filtering, part 3 <examples/na_filtering_part_3.py>` —
  temporal filtering
* :ghfile:`Optimising performance <examples/na_optimising_performance.py>` —
  :doc:`execution/index`

Legacy scripts
--------------

:ghdir:`examples/legacy` still uses ``kspaceFirstOrder2D`` / ``3D`` and
``SimulationOptions``. Those files are kept for comparison with older
scripts. They are not part of this learning path. See the
:doc:`migration/index`.
