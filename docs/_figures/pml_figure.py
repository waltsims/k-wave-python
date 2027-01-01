"""Write pml.png, pml.gif, and pml_late.png next to this script."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder, reshape_to_grid
from kwave.utils.mapgen import make_disc
from kwave.utils.pml import get_pml

HERE = Path(__file__).parent
N, DX, C = 128, 0.1e-3, 1500.0
N_FRAMES, VMAX, FPS = 40, 2.0, 12
EXTENT = [0.0, N * DX * 1e3, 0.0, N * DX * 1e3]
# size, alpha, title. The steep case is tuned so the interface reflection is visible at VMAX.
CASES = (
    (20, 0.0, "no PML: waves wrap around"),
    (4, 1000.0, "steep PML: waves reflect"),
    (20, 2.0, "tuned PML: waves absorbed"),
)


def absorption(pml_size, pml_alpha, dt):
    """Recover alpha(x) in Np/s from the half-step multiplier returned by get_pml."""
    pml = get_pml(N, DX, dt, C, pml_size, pml_alpha, staggered=False, dimension=1)
    return -2.0 / dt * np.log(pml.ravel())


def simulate(pml_size, pml_alpha):
    kgrid = kWaveGrid([N, N], [DX, DX])
    medium = kWaveMedium(sound_speed=C)
    source = kSource()
    source.p0 = 5.0 * make_disc(Vector([N, N]), Vector([N // 2, N // 2]), 8).astype(float)
    kgrid.makeTime(C)
    sensor = kSensor(mask=np.ones((N, N), dtype=bool), record=["p"])
    result = kspaceFirstOrder(
        kgrid, medium, source, sensor, pml_size=pml_size, pml_alpha=pml_alpha, backend="python", device="cpu", quiet=True
    )
    return reshape_to_grid(np.asarray(result["p"]), (N, N)), float(kgrid.dt)


def pressure_axes():
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5), constrained_layout=True)
    images = []
    for ax, (_, _, title) in zip(axes, CASES):
        im = ax.imshow(np.zeros((N, N)), origin="lower", cmap="RdBu_r", vmin=-VMAX, vmax=VMAX, extent=EXTENT)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(title)
        images.append(im)
    fig.colorbar(images[0], ax=axes, label="p (Pa)", fraction=0.046, pad=0.04)
    clock = fig.suptitle("t = 0.0 µs", fontsize=10)
    return fig, images, clock


def show_frame(images, clock, fields, step, dt):
    for im, field in zip(images, fields):
        im.set_data(field[:, :, step].T)
    clock.set_text(f"t = {step * dt * 1e6:.1f} µs")


def grab_rgb(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())


def save_gif(frames, path):
    """Quantize every frame to one 256-colour palette built from the whole clip."""
    width, height = frames[0].size
    sheet = Image.new("RGB", (width, height * len(frames)))
    for i, frame in enumerate(frames):
        sheet.paste(frame, (0, i * height))
    palette = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=int(1000 / FPS), loop=0, optimize=True)


def save_profile(dt):
    x_mm = (np.arange(N) + 0.5) * DX * 1e3
    fig, ax = plt.subplots(figsize=(4.6, 3.3), constrained_layout=True)
    for pml_size, pml_alpha, style in [(20, 2.0, "-"), (20, 4.0, "--"), (10, 2.0, ":")]:
        label = rf"$N_{{\mathrm{{pml}}}}={pml_size},\ \alpha_{{\mathrm{{pml}}}}={pml_alpha:g}$"
        ax.plot(x_mm, absorption(pml_size, pml_alpha, dt) / 1e6, style, lw=1.6, label=label)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel(r"$\alpha$ ($10^6$ Np/s)")
    ax.set_title("PML absorption profile")
    ax.legend(fontsize=8, frameon=False)
    out = HERE / "pml.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def save_gif_and_late(fields, dt):
    steps = np.linspace(0, fields[0].shape[-1] - 1, N_FRAMES, dtype=int)
    fig, images, clock = pressure_axes()
    frames = []
    for step in steps:
        show_frame(images, clock, fields, int(step), dt)
        frames.append(grab_rgb(fig))
    gif = HERE / "pml.gif"
    save_gif(frames, gif)
    # Reflection is clearest after the outgoing wave has met the layer and returned.
    late_step = int(steps[np.argmin(np.abs(steps * dt - 8.9e-6))])
    show_frame(images, clock, fields, late_step, dt)
    late = HERE / "pml_late.png"
    fig.savefig(late, dpi=120)
    plt.close(fig)
    return gif, late


def main():
    fields, dt = [], None
    for pml_size, pml_alpha, _ in CASES:
        field, dt = simulate(pml_size, pml_alpha)
        fields.append(field)
    print(save_profile(dt))
    for path in save_gif_and_late(fields, dt):
        print(path)


if __name__ == "__main__":
    main()
