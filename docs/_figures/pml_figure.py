"""Write docs/_figures/pml.png: PML absorption profiles and late-time pressure."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave.utils.mapgen import make_disc
from kwave.utils.pml import get_pml

OUT = Path(__file__).with_name("pml.png")
N, DX, C = 128, 0.1e-3, 1500.0
NT = 421  # late enough that a wave with pml_alpha=0 has wrapped


def absorption(pml_size, pml_alpha, dt):
    """Recover alpha(x) in Np/s from the half-step multiplier returned by get_pml."""
    pml = get_pml(N, DX, dt, C, pml_size, pml_alpha, staggered=False, dimension=1)
    return -2.0 / dt * np.log(pml.ravel())


def snapshot(pml_alpha):
    kgrid = kWaveGrid([N, N], [DX, DX])
    medium = kWaveMedium(sound_speed=C)
    source = kSource()
    source.p0 = 5.0 * make_disc(Vector([N, N]), Vector([N // 2, N // 2]), 8).astype(float)
    kgrid.makeTime(C)
    kgrid.setTime(NT, float(kgrid.dt))
    result = kspaceFirstOrder(kgrid, medium, source, pml_alpha=pml_alpha, backend="python", device="cpu", quiet=True)
    return np.asarray(result["p_final"]), float(kgrid.dt)


def main():
    p_wrap, dt = snapshot(0.0)
    p_pml, _ = snapshot(2.0)
    x_mm = (np.arange(N) + 0.5) * DX * 1e3

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.35), constrained_layout=True)
    ax = axes[0]
    for pml_size, pml_alpha, style in [(20, 2.0, "-"), (20, 4.0, "--"), (10, 2.0, ":")]:
        label = rf"$N_{{\mathrm{{pml}}}}={pml_size},\ \alpha_{{\mathrm{{pml}}}}={pml_alpha:g}$"
        ax.plot(x_mm, absorption(pml_size, pml_alpha, dt) / 1e6, style, lw=1.6, label=label)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel(r"$\alpha$ ($10^6$ Np/s)")
    ax.set_title("(a) absorption profile")
    ax.legend(fontsize=8, frameon=False)

    extent = [0.0, N * DX * 1e3, 0.0, N * DX * 1e3]
    for ax, field, title in (
        (axes[1], p_wrap, r"(b) $\mathrm{pml\_alpha}=0$"),
        (axes[2], p_pml, "(c) default PML"),
    ):
        im = ax.imshow(field.T, origin="lower", cmap="RdBu_r", vmin=-1.0, vmax=1.0, extent=extent)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(title)
    fig.colorbar(im, ax=axes[1:], label="p (Pa)", fraction=0.046, pad=0.04)

    fig.savefig(OUT, dpi=120)
    print(OUT)


if __name__ == "__main__":
    main()
