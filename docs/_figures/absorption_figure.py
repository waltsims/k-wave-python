"""Write absorption pulse figures and the analytic power-law plots."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from figure_helpers import grab_rgb, save_gif

from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave.utils.conversion import db2neper
from kwave.utils.signals import tone_burst

HERE = Path(__file__).parent
C0, RHO, ALPHA0_DB, Y, F0 = 1540.0, 1000.0, 0.75, 1.5, 5e6
NX, DX, SRC = 512, 40e-6, 40
DEPTHS = (80, 160, 240, 320)
N_FRAMES, FPS = 36, 12
Y_VALUES = (1.05, 1.5, 2.0)
FREQ = np.linspace(0.5e6, 10e6, 400)


def absorption_db_cm(freq, y, alpha0_db=ALPHA0_DB):
    """Power-law absorption in dB/cm. freq is in Hz; alpha0_db is dB/(MHz^y cm)."""
    return alpha0_db * (freq / 1e6) ** y


def phase_speed(freq, y, c0=C0, alpha0_db=ALPHA0_DB, f0=1e6):
    """Kramers-Kronig phase speed from Treeby & Cox 2010, Eq. (16)."""
    if abs(y - 2.0) < 1e-12:
        return np.full_like(freq, c0, dtype=float)
    alpha0 = db2neper(alpha0_db, y)
    omega, omega0 = 2 * np.pi * freq, 2 * np.pi * f0
    inv_c = 1 / c0 + alpha0 * np.tan(np.pi * y / 2) * (omega ** (y - 1) - omega0 ** (y - 1))
    return 1 / inv_c


def alpha_np_m(freq, y=Y, alpha0_db=ALPHA0_DB):
    """Power-law absorption in Np/m."""
    return db2neper(alpha0_db, y) * (2 * np.pi * np.maximum(freq, 0.0)) ** y


def simulate(absorbing, record_line=False):
    kgrid = kWaveGrid([NX], [DX])
    kgrid.makeTime(C0)
    medium = kWaveMedium(sound_speed=C0, density=RHO)
    if absorbing:
        medium = kWaveMedium(sound_speed=C0, density=RHO, alpha_coeff=ALPHA0_DB, alpha_power=Y)
    source = kSource()
    source.p_mask = np.zeros(NX, dtype=bool)
    source.p_mask[SRC] = True
    source.p = tone_burst(1.0 / float(kgrid.dt), F0, num_cycles=3, signal_length=int(kgrid.Nt))
    mask = np.ones(NX, dtype=bool) if record_line else np.isin(np.arange(NX), DEPTHS)
    sensor = kSensor(mask=mask, record=["p"])
    result = kspaceFirstOrder(kgrid, medium, source, sensor, quiet=True, backend="python", device="cpu")
    return np.asarray(result["p"]), float(kgrid.dt), np.asarray(kgrid.t_array).ravel()


def save_pulse(lossless, absorbing, dt, t):
    t_us = t * 1e6
    z_m = (np.array(DEPTHS) - SRC) * DX
    x_mm = z_m * 1e3
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(DEPTHS)))
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.0), constrained_layout=True)

    t0 = max(0.0, t_us[np.argmax(np.abs(lossless[0]))] - 1.2)
    t1 = t_us[np.argmax(np.abs(lossless[-1]))] + 1.2
    for i, (z, color) in enumerate(zip(x_mm, colors)):
        axes[0, 0].plot(t_us, lossless[i], color="0.7", lw=1.0)
        axes[0, 0].plot(t_us, absorbing[i], color=color, lw=1.4, label=rf"$z={z:.1f}\,\mathrm{{mm}}$")
    axes[0, 0].set_xlim(t0, t1)
    axes[0, 0].set_xlabel("time (µs)")
    axes[0, 0].set_ylabel("pressure (Pa)")
    axes[0, 0].set_title("traces: grey lossless, colour absorbing")
    axes[0, 0].legend(fontsize=8, frameon=False)

    freq = np.fft.rfftfreq(absorbing.shape[1], dt)
    spec0 = np.abs(np.fft.rfft(absorbing[0]))
    scale = spec0.max()
    for i, color in enumerate(colors):
        spec = np.abs(np.fft.rfft(absorbing[i]))
        axes[0, 1].plot(freq / 1e6, spec / scale, color=color, lw=1.4)
        if i:
            decay = np.exp(-alpha_np_m(freq) * (z_m[i] - z_m[0]))
            axes[0, 1].plot(freq / 1e6, spec0 * decay / scale, color=color, lw=1.0, ls="--")
    axes[0, 1].set_xlim(1.0, 10.0)
    axes[0, 1].set_xlabel("frequency (MHz)")
    axes[0, 1].set_ylabel("spectrum / first-sensor peak")
    axes[0, 1].set_title("spectra; dashed = analytic decay")

    peak_l = np.max(np.abs(lossless), axis=1)
    peak_a = np.max(np.abs(absorbing), axis=1)
    axes[1, 0].plot(x_mm, peak_l / peak_l[0], "o-", color="0.5", label="lossless")
    axes[1, 0].plot(x_mm, peak_a / peak_a[0], "o-", color="C0", label="absorbing")
    axes[1, 0].plot(x_mm, np.exp(-alpha_np_m(F0) * (z_m - z_m[0])), "k--", lw=1.2, label=r"$e^{-\alpha(f_0)\Delta z}$")
    axes[1, 0].set_xlabel("distance from source (mm)")
    axes[1, 0].set_ylabel("peak / first sensor")
    axes[1, 0].legend(fontsize=8, frameon=False)

    centroid = []
    for i in range(len(DEPTHS)):
        weight = np.abs(np.fft.rfft(absorbing[i])) ** 2
        centroid.append(np.sum(freq * weight) / np.sum(weight) / 1e6)
    axes[1, 1].plot(x_mm, centroid, "o-", color="C3")
    axes[1, 1].set_xlabel("distance from source (mm)")
    axes[1, 1].set_ylabel("spectral centroid (MHz)")
    axes[1, 1].set_title("centre frequency falls with depth")

    out = HERE / "absorption_pulse.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def save_pulse_gif(field_l, field_a, dt):
    x_mm = np.arange(NX) * DX * 1e3
    # Stop once the pulse has crossed the last sensor; later frames are empty.
    t_end = ((DEPTHS[-1] - SRC) * DX / C0) + 1.6e-6
    last = min(field_l.shape[-1] - 1, int(t_end / dt))
    steps = np.linspace(0, last, N_FRAMES, dtype=int)
    vmax = 1.05 * max(np.max(np.abs(field_l)), np.max(np.abs(field_a)))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), constrained_layout=True, sharey=True)
    lines = []
    for ax, title in zip(axes, ("lossless", "absorbing")):
        (line,) = ax.plot(x_mm, np.zeros(NX), lw=1.4)
        ax.set_xlim(x_mm[0], x_mm[-1])
        ax.set_ylim(-vmax, vmax)
        ax.set_xlabel("x (mm)")
        ax.set_title(title)
        lines.append(line)
    axes[0].set_ylabel("pressure (Pa)")
    clock = fig.suptitle("t = 0.0 µs", fontsize=10)
    frames = []
    for step in steps:
        lines[0].set_ydata(field_l[:, step])
        lines[1].set_ydata(field_a[:, step])
        clock.set_text(f"t = {step * dt * 1e6:.1f} µs")
        frames.append(grab_rgb(fig))
    gif = HERE / "absorption_pulse.gif"
    save_gif(frames, gif, FPS)
    late = HERE / "absorption_pulse_late.png"
    fig.savefig(late, dpi=120)
    plt.close(fig)
    return gif, late


def save_power_law():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), constrained_layout=True)
    mhz = FREQ / 1e6
    styles = {1.05: "-", 1.5: "-", 2.0: "--"}
    for y in Y_VALUES:
        label = rf"$y={y:g}$"
        axes[0].plot(mhz, absorption_db_cm(FREQ, y), styles[y], lw=1.8, label=label)
        axes[1].plot(
            mhz,
            phase_speed(FREQ, y) - C0,
            styles[y],
            lw=2.2 if y == 2.0 else 1.6,
            label=label,
            zorder=3 if y == 2.0 else 2,
        )
    axes[0].set_xlabel("frequency (MHz)")
    axes[0].set_ylabel("absorption (dB/cm)")
    axes[0].set_title("(a)")
    axes[1].axhline(0.0, color="0.55", lw=0.8, zorder=1)
    axes[1].axvline(1.0, color="0.55", lw=0.8, ls=":")
    axes[1].set_xlabel("frequency (MHz)")
    axes[1].set_ylabel(r"$c(f)-c_0$ (m/s)")
    axes[1].set_title("(b)")
    for ax in axes:
        ax.legend(fontsize=8, frameon=False)
        ax.set_xlim(0.5, 10)
    out = HERE / "absorption.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main():
    lossless, dt, t = simulate(False)
    absorbing, _, _ = simulate(True)
    print(save_pulse(lossless, absorbing, dt, t))
    field_l, _, _ = simulate(False, record_line=True)
    field_a, _, _ = simulate(True, record_line=True)
    for path in save_pulse_gif(field_l, field_a, dt):
        print(path)
    print(save_power_law())


if __name__ == "__main__":
    main()
