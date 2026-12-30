Using k-wave-python from an agent
=================================

.. literalinclude:: ../../kwave/agent/help.txt
   :language: text

Not supported
-------------

The agent interface covers unified ``kspaceFirstOrder()`` acoustic runs.
It does not accept axisymmetric simulations, elastic media, transducers
(``NotATransducer`` / ``kWaveTransducerSimple``), ``kWaveArray`` objects
(pass precomputed masks and signals with ``order="C"``), sensor directivity
or frequency response, heterogeneous ``alpha_power``, or time reversal.

Library API
-----------

.. automodule:: kwave.agent
   :members:
