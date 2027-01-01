"""Write absorption.png next to this script."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from kwave.utils.conversion import db2neper

HERE = Path(__file__).parent
C0, ALPHA0_DB, F0 = 1540.0, 0.75, 1e6  # m/s, dB/(MHz^y cm), reference frequency
Y_VALUES = (1.05, 1.5, 2.0)
FREQ = np.linspace(0.5e6, 10e6, 400)


def absorption_db_cm(freq, y, alpha0_db=ALPHA0_DB):
    """Power-law absorption in dB/cm. freq is in Hz; alpha0_db is dB/(MHz^y cm)."""
    return alpha0_db * (freq / 1e6) ** y


def phase_speed(freq, y, c0=C0, alpha0_db=ALPHA0_DB, f0=F0):
    """Kramers-Kronig phase speed from Treeby & Cox 2010, Eq. (16)."""
    if abs(y - 2.0) < 1e-12:
        return np.full_like(freq, c0, dtype=float)
    alpha0 = db2neper(alpha0_db, y)
    omega, omega0 = 2 * np.pi * freq, 2 * np.pi * f0
    inv_c = 1 / c0 + alpha0 * np.tan(np.pi * y / 2) * (omega ** (y - 1) - omega0 ** (y - 1))
    return 1 / inv_c


def main():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), constrained_layout=True)
    mhz = FREQ / 1e6
    for y in Y_VALUES:
        label = rf"$y={y:g}$"
        axes[0].plot(mhz, absorption_db_cm(FREQ, y), lw=1.6, label=label)
        axes[1].plot(mhz, phase_speed(FREQ, y) - C0, lw=1.6, label=label)
    axes[0].set_xlabel("frequency (MHz)")
    axes[0].set_ylabel("absorption (dB/cm)")
    axes[0].set_title("(a)")
    axes[1].axhline(0.0, color="0.5", lw=0.8)
    axes[1].axvline(F0 / 1e6, color="0.5", lw=0.8, ls=":")
    axes[1].set_xlabel("frequency (MHz)")
    axes[1].set_ylabel(r"$c(f)-c_0$ (m/s)")
    axes[1].set_title("(b)")
    for ax in axes:
        ax.legend(fontsize=8, frameon=False)
        ax.set_xlim(0.5, 10)
    out = HERE / "absorption.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
