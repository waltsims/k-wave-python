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
    .apt_install("libhdf5-103-1", "libhdf5-hl-100", "libgomp1")
    .add_local_dir(str(REPO), remote_path="/root/k-wave-python", copy=True, ignore=[".git", ".venv", "**/__pycache__", "kwave/bin"])
    .workdir("/root/k-wave-python")
    .run_commands('pip install -e ".[gpu]"')
)

app = modal.App("k-wave-gpu-tests", image=image)


@app.function(gpu="T4", timeout=600)
def run_smoke_tests():
    import json
    import subprocess
    import sys

    import numpy as np

    import kwave
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    sys.path.insert(0, "/root/k-wave-python")
    from examples.ivp_3D_simulation import setup as setup_3d
    from examples.ivp_homogeneous_medium import setup as setup_2d

    print(subprocess.check_output(["nvidia-smi", "-L"], text=True), end="")

    cuda_bin = kwave.BINARY_PATH / "kspaceFirstOrder-CUDA"
    metadata = json.loads((kwave.BINARY_PATH / "kspaceFirstOrder-CUDA_metadata.json").read_text())
    assert cuda_bin.exists(), f"CUDA binary missing at {cuda_bin}"
    assert metadata["version"] == kwave.BINARY_VERSION == "v1.4.3", metadata

    def run(setup, **kwargs):
        kgrid, medium, source = setup()
        kgrid.setTime(25, kgrid.dt)
        sensor = kSensor(mask=np.ones(tuple(int(n) for n in kgrid.N), dtype=bool))
        return kspaceFirstOrder(kgrid, medium, source, sensor, pml_inside=True, quiet=True, **kwargs)

    def check(label, got, ref):
        np.testing.assert_allclose(got["p"], ref["p"], rtol=1e-4, atol=1e-5)
        print(f"{label}: max|diff|={np.max(np.abs(got['p'] - ref['p'])):.3e}")

    for name, setup in (("2D", setup_2d), ("3D", setup_3d)):
        cpu = run(setup, backend="python", device="cpu")
        check(f"{name} cpp GPU", run(setup, backend="cpp", device="gpu"), cpu)
        check(f"{name} python GPU", run(setup, backend="python", device="gpu"), cpu)
        cpu32 = run(setup, backend="python", device="cpu", dtype=np.float32)
        check(f"{name} python GPU float32", run(setup, backend="python", device="gpu", dtype=np.float32), cpu32)

    import tempfile

    from kwave.agent import run as agent_run

    kgrid, medium, source = setup_2d()
    kgrid.setTime(25, kgrid.dt)
    config = {
        "grid": {"N": [int(n) for n in kgrid.N], "spacing": [float(d) for d in kgrid.spacing], "Nt": int(kgrid.Nt), "dt": float(kgrid.dt)},
        "medium": {"sound_speed": 1500.0, "density": 1000.0, "alpha_coeff": 0.75, "alpha_power": 1.5},
        "source": {"p0": np.asarray(source.p0).tolist()},
        "sensor": {"record": ["p"]},
        "options": {"backend": "cpp", "device": "gpu", "pml_inside": True, "smooth_p0": False},
    }
    with tempfile.TemporaryDirectory() as out:
        run_dir = Path(out) / "run"
        manifest = agent_run(config, run_dir)
        pressure = np.load(run_dir / "p.npy")
        assert pressure.shape == (int(np.prod(kgrid.N)), int(kgrid.Nt))
        assert np.isfinite(pressure).all()
        assert np.max(np.abs(pressure)) > 0
        print(f"2D agent cpp GPU: shape={manifest['outputs']['p']['shape']}")


@app.local_entrypoint()
def main(gpu: str = "T4"):
    gpu = gpu.upper()
    if gpu not in GPUS:
        raise SystemExit(f"Unknown GPU {gpu!r}. Choose one of: {', '.join(GPUS)}")
    run_smoke_tests.with_options(gpu=gpu).remote()
