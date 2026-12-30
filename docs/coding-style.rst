Coding style
============

Use small functions with explicit inputs and a short orchestration function.
Apply these conventions to new and changed code.

Function boundaries
-------------------

* Give each function one responsibility. Separate parsing, validation,
  execution, persistence, and presentation.
* Let entry points show the workflow through named operations. For example,
  the recipe runner creates inputs, runs each recipe, demonstrates error
  recovery, and plots the result.
* Pass dependencies through arguments and return results. Avoid shared mutable
  state and functions that silently modify their input configuration.
* Keep resource ownership and failure handling visible. The function that
  reserves a run directory also owns its failure record; context managers own
  temporary directories and streams.
* Extract a helper when its name describes a meaningful operation, or when it
  removes duplicated logic. Avoid wrappers that merely rename an expression.
* Use plain functions by default. Introduce classes only when behavior depends
  on persistent state; do not create a class just to group helpers.
* Judge function length by responsibility and readability, not a fixed line
  count. Keep cohesive numerical calculations together when splitting them
  would obscure the equations.

Imports
-------

* Put imports at module scope, grouped as standard library, third-party, and
  project imports. Use Ruff to order them.
* Keep solver-backend and other heavy imports lazy so ``import kwave`` and
  ``kspaceFirstOrder`` do not load unused engines. Do not use dynamic import
  calls to conceal dependencies.
* Guard optional dependency imports at module scope. A missing optional
  dependency must not prevent unrelated functionality from loading; report
  its absence when the feature is requested.
* Resolve circular dependencies by moving shared code to a suitable module.
* Use module-scope TYPE_CHECKING blocks for type-only dependencies.

Names, comments, and documentation
----------------------------------

* Use names that describe the operation and the data. Make control flow clear
  enough to read without a prose explanation.
* Keep docstrings short. Document public contracts, units, array conventions,
  side effects, and non-obvious constraints when callers need them.
* Comments explain reasons, scientific assumptions, and numerical conventions.
  Do not narrate obvious statements or preserve abandoned design decisions.
* Keep one source for each documentation topic and link to it.

Testing and formatting
----------------------

* Test observable behavior: numerical results, saved artifacts, CLI streams,
  errors, and resource cleanup. Avoid tests coupled to private helper layout.
* Preserve meaningful regression tests when extracting helpers. Update mocks
  where dependencies are looked up, and verify optional-dependency behavior.
* Run the relevant tests, Ruff lint and formatting, and whitespace checks.
  The configured line length is 140.
