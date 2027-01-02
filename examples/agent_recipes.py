"""Reproducible CPU recipes and an input-error recovery example."""

import argparse
import copy
import json
import tempfile
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from kwave.agent import KWaveInputError, plan, run


def create_output_directory(out):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    return root


def create_recipe_inputs(root):
    shape = (32, 32)
    p0 = np.zeros(shape)
    p0[14:18, 14:18] = 1.0
    np.save(root / "p0.npy", p0, allow_pickle=False)
    mask = np.zeros(shape, dtype=bool)
    mask[20, 16] = True
    np.save(root / "mask.npy", mask, allow_pickle=False)
    return {
        "grid": {"N": list(shape), "spacing": [1e-4, 1e-4], "Nt": 24, "dt": 1e-8},
        "medium": {"sound_speed": 1500, "density": 1000},
        "source": {"p0": {"path": "p0.npy"}},
        "sensor": {"mask": {"path": "mask.npy"}, "record": ["p"]},
        "options": {"pml_size": 4, "smooth_p0": False},
    }


def run_recipe(config, root, name):
    path = root / (name + ".json")
    path.write_text(json.dumps(config))
    return run(plan(path), root / name)


def run_initial_pressure_recipe(config, root):
    return run_recipe(config, root, "initial")


def run_heterogeneous_medium_recipe(config, root):
    config = copy.deepcopy(config)
    speed = np.full(config["grid"]["N"], 1500.0)
    speed[16:] = 1550
    np.save(root / "speed.npy", speed, allow_pickle=False)
    config["medium"].update(sound_speed={"path": "speed.npy"}, alpha_coeff=0.1, alpha_power=1.5)
    return run_recipe(config, root, "heterogeneous")


def run_time_source_recipe(config, root):
    config = copy.deepcopy(config)
    np.save(root / "signal.npy", np.sin(np.arange(config["grid"]["Nt"]) * 0.4), allow_pickle=False)
    config["source"] = {"p_mask": config["sensor"]["mask"], "p": {"path": "signal.npy"}}
    return run_recipe(config, root, "time_source")


def demonstrate_input_recovery(config, root):
    config = copy.deepcopy(config)
    config["source"]["p0"] = np.load(root / config["source"]["p0"]["path"], allow_pickle=False)
    mask = np.load(root / config["sensor"]["mask"]["path"], allow_pickle=False)
    config["sensor"]["mask"] = [[1, 0]]
    try:
        plan(config, array_dir=root / "repaired.arrays")
    except KWaveInputError as exc:
        assert exc.field == "sensor.mask"
        (root / "diagnosed-error.json").write_text(json.dumps(exc.to_dict()))
    else:
        raise AssertionError("Invalid sensor mask was accepted")
    config["sensor"]["mask"] = mask
    plan(config, array_dir=root / "repaired.arrays")


def plot_pressure(run_directory, output):
    manifest = json.loads((run_directory / "manifest.json").read_text())
    values = np.load(run_directory / manifest["outputs"]["p"]["path"], allow_pickle=False)
    figure = Figure()
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(np.arange(values.shape[1]) * manifest["config"]["grid"]["dt"], values[0])
    axes.set(xlabel="Time (s)", ylabel="Pressure (Pa)")
    figure.savefig(output)


def main(out):
    root = create_output_directory(out)
    config = create_recipe_inputs(root)
    run_initial_pressure_recipe(config, root)
    run_heterogeneous_medium_recipe(config, root)
    run_time_source_recipe(config, root)
    demonstrate_input_recovery(config, root)
    plot_pressure(root / "initial", root / "pressure.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", help="New output directory; defaults to a unique temporary directory")
    args = parser.parse_args()
    output = args.out or str(Path(tempfile.mkdtemp(prefix="kwpy-recipes-")) / "results")
    main(output)
    print(f"Results: {output}")
