---
name: Help Desk
about: Ask a specific question about installing or using k-wave-python.
title: "[Help Desk] "
labels: ''
assignees: ''

---

## Before asking

- Check the [documentation](https://k-wave-python.readthedocs.io/en/latest/) and [examples](https://github.com/waltsims/k-wave-python/tree/master/examples) first.
- Ask a specific question. Code dumps without a clear question or explanation of the problem will be closed without comment.
- Use the Bug report template if you have identified a defect in k-wave-python.

## Question

<!-- Describe what you are trying to do, what you expected, and what happened instead. -->

## What have you tried?

<!-- Describe your troubleshooting steps and their results. Link to the documentation, examples, issues, or other resources you consulted. -->

## Minimal example

<!-- Provide the smallest runnable example that reproduces the problem, including imports, inputs, and the command used to run it. Avoid posting an entire project. -->

```python
# Your minimal example here
```

## Error and diagnostic output

<!-- Paste the full traceback or build output as text. For kspaceFirstOrder(), rerun with quiet=False and debug=True. For legacy entry points, set verbose_level=2 in your existing SimulationExecutionOptions, keeping your CPU/GPU choice unchanged. -->

```text
Paste output here
```

## Environment

Run these commands in the same Python environment as your failing code and paste the output below.
If a command fails, include its error.

```shell
python -c "import platform, sys; print('Python:', sys.version); print('OS:', platform.platform()); print('Architecture:', platform.machine())"
python -c "from importlib.metadata import distributions; names = {'k-wave-python', 'numpy', 'scipy'}; found = {d.metadata['Name'].lower(): d.version for d in distributions() if d.metadata['Name']}; print('\n'.join(name + ': ' + found.get(name, 'not installed') for name in sorted(names)))"
```

For GPU runs, also include the GPU model and driver information from `nvidia-smi`.
If compiling CUDA code, include the output of `nvcc --version` as well.

```text
Paste environment output here
```

- Installation method (pip, uv, source checkout, etc.):
- Backend (`python` or `cpp`) and device (`cpu` or `gpu`):
- For a source checkout, commit (`git rev-parse HEAD`):
- For the C++ backend, binary version from the diagnostic output and any custom binary path:
