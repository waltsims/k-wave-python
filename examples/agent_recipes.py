"""Small reproducible CPU recipes and a deliberate input-error recovery exercise."""

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kwave.agent import KWaveInputError, inspect_run, plan, run


def main(out):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    shape = (32, 32)
    p0 = np.zeros(shape)
    p0[14:18, 14:18] = 1.0
    np.save(root / "p0.npy", p0)
    mask = np.zeros(shape, dtype=bool)
    mask[20, 16] = True
    base = {
        "grid": {"N": list(shape), "spacing": [1e-4, 1e-4], "Nt": 24, "dt": 1e-8},
        "medium": {"sound_speed": 1500, "density": 1000},
        "source": {"p0": {"path": "p0.npy"}},
        "sensor": {"mask": mask.tolist(), "record": ["p"]},
        "options": {"pml_size": 4, "smooth_p0": False},
    }
    for name in ("initial", "heterogeneous", "time_source"):
        cfg = json.loads(json.dumps(base))
        if name == "heterogeneous":
            speed = np.full(shape, 1500.0)
            speed[16:] = 1550
            np.save(root / "speed.npy", speed)
            cfg["medium"].update(sound_speed={"path": "speed.npy"}, alpha_coeff=0.1, alpha_power=1.5)
        elif name == "time_source":
            cfg["source"] = {"p_mask": mask.tolist(), "p": np.sin(np.arange(24) * 0.4).tolist()}
        path = root / (name + ".json")
        path.write_text(json.dumps(cfg))
        resolved = plan(path)
        run(resolved, root / name)
        inspect_run(root / name)
    bad = json.loads(json.dumps(base))
    bad["source"]["p0"] = p0.tolist()
    bad["sensor"]["mask"] = [[1, 0]]
    try:
        plan(bad)
    except KWaveInputError as exc:
        assert exc.field == "sensor.mask"
        (root / "diagnosed-error.json").write_text(json.dumps(exc.to_dict()))
    else:
        raise AssertionError("Invalid sensor mask was accepted")
    # Correct the mask and verify that the repaired input validates.
    bad["sensor"]["mask"] = mask.tolist()
    plan(bad)
    manifest = inspect_run(root / "initial")
    values = np.load(root / "initial" / manifest["outputs"]["p"]["path"])
    fig, ax = plt.subplots()
    ax.plot(np.arange(values.shape[1]) * base["grid"]["dt"], values[0])
    ax.set(xlabel="Time (s)", ylabel="Pressure (Pa)")
    fig.savefig(root / "pressure.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", help="New output directory; defaults to a unique temporary directory")
    args = parser.parse_args()
    output = args.out or str(Path(tempfile.mkdtemp(prefix="kwpy-recipes-")) / "results")
    main(output)
    print(f"Results: {output}")
