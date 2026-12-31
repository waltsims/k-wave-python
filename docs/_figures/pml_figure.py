"""Write docs/_figures/pml.png, pml.gif, and pml_late.png."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter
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
N_FRAMES, VMAX, FPS = 50, 2.0, 12
EXTENT = [0.0, N * DX * 1e3, 0.0, N * DX * 1e3]


def absorption(pml_size, pml_alpha, dt):
    """Recover alpha(x) in Np/s from the half-step multiplier returned by get_pml."""
    pml = get_pml(N, DX, dt, C, pml_size, pml_alpha, staggered=False, dimension=1)
    return -2.0 / dt * np.log(pml.ravel())


def simulate(pml_alpha):
    kgrid = kWaveGrid([N, N], [DX, DX])
    medium = kWaveMedium(sound_speed=C)
    source = kSource()
    source.p0 = 5.0 * make_disc(Vector([N, N]), Vector([N // 2, N // 2]), 8).astype(float)
    kgrid.makeTime(C)
    sensor = kSensor(mask=np.ones((N, N), dtype=bool), record=["p"])
    result = kspaceFirstOrder(kgrid, medium, source, sensor, pml_alpha=pml_alpha, backend="python", device="cpu", quiet=True)
    return reshape_to_grid(np.asarray(result["p"]), (N, N)), float(kgrid.dt)


def pressure_axes():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), constrained_layout=True)
    images = []
    for ax, title in zip(axes, ("no PML: waves wrap around", "PML: waves absorbed")):
        im = ax.imshow(np.zeros((N, N)), origin="lower", cmap="RdBu_r", vmin=-VMAX, vmax=VMAX, extent=EXTENT)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(title)
        images.append(im)
    fig.colorbar(images[0], ax=axes, label="p (Pa)", fraction=0.046, pad=0.04)
    clock = fig.suptitle("t = 0.0 us", fontsize=10)
    return fig, images, clock


def show_frame(images, clock, p_wrap, p_pml, step, dt):
    images[0].set_data(p_wrap[:, :, step].T)
    images[1].set_data(p_pml[:, :, step].T)
    clock.set_text(f"t = {step * dt * 1e6:.1f} us")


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


def save_gif_and_late(p_wrap, p_pml, dt):
    steps = np.linspace(0, p_wrap.shape[-1] - 1, N_FRAMES, dtype=int)
    fig, images, clock = pressure_axes()
    gif = HERE / "pml.gif"
    writer = PillowWriter(fps=FPS)
    with writer.saving(fig, gif, dpi=100):
        for step in steps:
            show_frame(images, clock, p_wrap, p_pml, int(step), dt)
            writer.grab_frame()
    show_frame(images, clock, p_wrap, p_pml, int(steps[-1]), dt)
    late = HERE / "pml_late.png"
    fig.savefig(late, dpi=120)
    plt.close(fig)

    frames = []
    with Image.open(gif) as im:
        for i in range(im.n_frames):
            im.seek(i)
            frames.append(im.convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=128))
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0, optimize=True)
    return gif, late


def main():
    p_wrap, dt = simulate(0.0)
    p_pml, _ = simulate(2.0)
    print(save_profile(dt))
    for path in save_gif_and_late(p_wrap, p_pml, dt):
        print(path)


if __name__ == "__main__":
    main()
