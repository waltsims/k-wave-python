"""GPU smoke tests for k-wave-python on Modal.

Setup:
  1. Create a token at https://modal.com/settings/tokens
  2. Export MODAL_TOKEN_ID and MODAL_TOKEN_SECRET (or run `modal setup`)
  3. On the free Starter plan ($30/month credits), set a $0 spend limit at
     https://modal.com/settings/usage so jobs stop instead of charging you.
     A $30 workspace budget with those credits leaves a $0 out-of-pocket cap.

Usage:
  modal run ci/modal_gpu_test.py
  modal run ci/modal_gpu_test.py --gpu b200

CI runs this on pushes to master and on manual workflow_dispatch.
"""

from pathlib import Path

import modal

GPUS = ("T4", "L4", "A10G", "A100", "H100", "H200", "B200")
REPO = Path(__file__).resolve().parent.parent

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.2-runtime-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("libhdf5-103-1", "libhdf5-hl-100", "libgl1", "libglib2.0-0")
    .pip_install("hatchling", "cupy-cuda12x")
    .add_local_dir(str(REPO), remote_path="/root/k-wave-python", copy=True, ignore=[".git", ".venv", "**/__pycache__", "kwave/bin"])
    .workdir("/root/k-wave-python")
    .run_commands("pip install --no-build-isolation -e .")
)

app = modal.App("k-wave-gpu-tests", image=image)


@app.function(gpu="T4", timeout=600)
def run_smoke_tests():
    import json
    import subprocess

    import numpy as np

    import kwave
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    print(subprocess.check_output(["nvidia-smi", "-L"], text=True), end="")

    cuda_bin = kwave.BINARY_PATH / "kspaceFirstOrder-CUDA"
    metadata = json.loads((kwave.BINARY_PATH / "kspaceFirstOrder-CUDA_metadata.json").read_text())
    assert cuda_bin.exists(), f"CUDA binary missing at {cuda_bin}"
    assert metadata["version"] == kwave.BINARY_VERSION == "v1.4.2", metadata

    n = 32
    kgrid = kWaveGrid(Vector([n, n]), Vector([0.1e-3, 0.1e-3]))
    kgrid.setTime(20, 1e-8)
    source = kSource()
    source.p0 = np.zeros((n, n))
    source.p0[n // 2, n // 2] = 1.0
    sensor = kSensor(mask=np.ones((n, n), dtype=bool))
    medium = kWaveMedium(sound_speed=1500)
    sim = dict(pml_inside=True, pml_size=4, quiet=True)

    cpu = kspaceFirstOrder(kgrid, medium, source, sensor, backend="python", device="cpu", **sim)
    gpu = kspaceFirstOrder(kgrid, medium, source, sensor, backend="cpp", device="gpu", **sim)
    np.testing.assert_allclose(gpu["p"], cpu["p"], rtol=1e-4, atol=1e-5)
    print(f"cpp GPU matches python CPU: max|diff|={np.max(np.abs(gpu['p'] - cpu['p'])):.3e}")

    try:
        import cupy as cp
    except ImportError:
        print("CuPy not installed; skipping CuPy smoke check")
        return

    x = cp.arange(8, dtype=cp.float32)
    assert float((x * x).sum()) == 140.0
    name = cp.cuda.runtime.getDeviceProperties(0)["name"]
    print(f"CuPy OK on {name.decode() if isinstance(name, bytes) else name}")


@app.local_entrypoint()
def main(gpu: str = "T4"):
    gpu = gpu.upper()
    if gpu not in GPUS:
        raise SystemExit(f"Unknown GPU {gpu!r}. Choose one of: {', '.join(GPUS)}")
    run_smoke_tests.with_options(gpu=gpu).remote()
