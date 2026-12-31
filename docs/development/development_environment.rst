Development Environment
=======================

Overview
--------
k-Wave-python provides both a pure Python/NumPy solver and an interface to pre-compiled C++ binaries. The Python backend works out of the box — no extra dependencies needed.

Environment Setup
-----------------

1. Install `uv <https://docs.astral.sh/uv/getting-started/installation/>`_

2. Clone and install:

.. code-block:: bash

    git clone https://github.com/waltsims/k-wave-python
    cd k-wave-python
    uv sync --extra dev --extra test
    uv run pre-commit install

Testing
-------

.. code-block:: bash

    uv run pytest

Most tests run without MATLAB. Tests that need MATLAB reference data will skip gracefully if the references are not available.

.. note::
   **Without MATLAB:** Download pre-generated references from
   `GitHub CI <https://nightly.link/waltsims/k-wave-python/workflows/pytest/master/matlab_reference_test_values.zip>`_
   and unpack into ``tests/matlab_test_data_collectors/python_testers/collectedValues/``.

Test coverage:

.. code-block:: bash

    uv run coverage run

Running Examples
~~~~~~~~~~~~~~~~

.. code-block:: bash

    uv run examples/ivp_homogeneous_medium.py

Force CPU (skip GPU even if available):

.. code-block:: bash

    KWAVE_FORCE_CPU=1 uv run examples/ivp_homogeneous_medium.py

Publishing
----------

Releases are published from GitHub with Trusted Publishing (OIDC). Create a GitHub Release whose tag matches ``kwave.__version__`` (for example ``v0.7.0``). The ``release.yml`` workflow builds the sdist and wheel, smoke-tests the wheel, uploads to PyPI, and (from v0.9.0) builds the C++ binaries in ``cpp/`` and attaches them to the same GitHub Release. No PyPI token is stored in the repository.

Maintainers can also run the workflow manually to build and verify, and optionally publish to TestPyPI.
