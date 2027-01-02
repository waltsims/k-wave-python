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
# Default CFL 0.3 leaves a ~2 m/s phase-speed bias; 0.02 brings it inside the line width.
CFL = 0.02


def absorption_db_cm(freq, y, alpha0_db=ALPHA0_DB):
    """Power-law absorption in dB/cm. freq is in Hz; alpha0_db is dB/(MHz^y cm)."""
    return alpha0_db * (freq / 1e6) ** y


def phase_speed(freq, y, c0=C0, alpha0_db=ALPHA0_DB, f0=1e6):
    """Kramers-Kronig phase speed, Treeby & Cox 2010 Eq. (16).

    ``c0`` is the thermodynamic speed used by the solver. Eq. (16) is
    anchored at ``f0`` with the Eq. (18) phase speed, which is the same
    curve written about that reference.
    """
    if abs(y - 2.0) < 1e-12:
        return np.full_like(np.asarray(freq, dtype=float), c0)
    alpha0 = db2neper(alpha0_db, y)
    omega = 2 * np.pi * np.asarray(freq, dtype=float)
    omega0 = 2 * np.pi * f0
    cv0 = 1 / (1 / c0 + alpha0 * np.tan(np.pi * y / 2) * omega0 ** (y - 1))
    inv_c = 1 / cv0 + alpha0 * np.tan(np.pi * y / 2) * (omega ** (y - 1) - omega0 ** (y - 1))
    return 1 / inv_c


def spectrum(traces, dt, nfft=None):
    traces = np.atleast_2d(traces)
    nfft = traces.shape[-1] if nfft is None else nfft
    freq = np.fft.rfftfreq(nfft, dt)
    return freq, np.fft.rfft(traces, n=nfft, axis=-1)


def phase_delay(near, far, dt, dz, floor=0.05):
    """Unwrapped phase of ``near`` minus ``far``, locked to the travel time at the spectral peak."""
    freq, spec = spectrum(np.stack([near, far]), dt)
    dphi = np.unwrap(np.angle(spec[0]) - np.angle(spec[1]))
    # A noisy bin can slip the unwrap by 2π; lock the branch to the travel time at the spectral peak.
    peak = int(np.argmax(np.abs(spec[1])))
    dphi += 2 * np.pi * np.round((2 * np.pi * freq[peak] * dz / C0 - dphi[peak]) / (2 * np.pi))
    loud = (np.abs(spec[0]) > floor * np.abs(spec[0]).max()) & (np.abs(spec[1]) > floor * np.abs(spec[1]).max())
    return freq, dphi, loud & (freq > 0)


def phase_velocity(near, far, dt, dz):
    """Phase speed from the unwrapped spectral phase difference."""
    freq, dphi, loud = phase_delay(near, far, dt, dz)
    band = loud & (dphi > 0)
    speed = np.full(freq.shape, np.nan)
    speed[band] = 2 * np.pi * freq[band] * dz / dphi[band]
    return freq, speed


def stft(trace, dt, window_s=1.6e-6, hop=4, pad_factor=4):
    """Short-time spectrum. ``hop`` is in samples; the FFT is zero-padded by ``pad_factor``."""
    nperseg = max(32, int(window_s / dt))
    edge = nperseg // 2
    trace = np.pad(np.asarray(trace), edge)
    window = np.hanning(nperseg)
    starts = np.arange(0, len(trace) - nperseg + 1, hop)
    frames = np.lib.stride_tricks.sliding_window_view(trace, nperseg)[::hop] * window
    freq, spec = spectrum(frames, dt, nfft=pad_factor * nperseg)
    time = (starts + nperseg / 2 - edge) * dt
    return freq, time, np.abs(spec).T


def alpha_np_m(freq, y=Y, alpha0_db=ALPHA0_DB):
    """Power-law absorption in Np/m."""
    return db2neper(alpha0_db, y) * (2 * np.pi * np.maximum(freq, 0.0)) ** y


def simulate(absorbing, record_line=False):
    kgrid = kWaveGrid([NX], [DX])
    kgrid.makeTime(C0, cfl=CFL)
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
    # One column and larger type so the panels stay readable at phone width.
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14})
    fig = plt.figure(figsize=(6.4, 17.4), constrained_layout=True)
    grid = fig.add_gridspec(5, 1)
    axes = np.array([[fig.add_subplot(grid[r, 0])] for r in range(4)])

    t0 = max(0.0, t_us[np.argmax(np.abs(lossless[0]))] - 1.2)
    t1 = t_us[np.argmax(np.abs(lossless[-1]))] + 1.2
    for i, (z, color) in enumerate(zip(x_mm, colors)):
        axes[0, 0].plot(t_us, lossless[i], color="0.7", lw=1.0)
        axes[0, 0].plot(t_us, absorbing[i], color=color, lw=1.6, label=rf"$z={z:.1f}\,\mathrm{{mm}}$")
    axes[0, 0].set_xlim(t0, t1)
    axes[0, 0].set_xlabel("time (µs)")
    axes[0, 0].set_ylabel("pressure (Pa)")
    axes[0, 0].set_title("traces: grey lossless, colour absorbing")
    axes[0, 0].legend(fontsize=13, frameon=False, ncol=2, loc="upper right")

    freq, spec = spectrum(absorbing, dt)
    spec = np.abs(spec)
    spec0 = spec[0]
    scale = spec0.max()
    for i, color in enumerate(colors):
        axes[1, 0].plot(freq / 1e6, spec[i] / scale, color=color, lw=1.6)
        if i:
            decay = np.exp(-alpha_np_m(freq) * (z_m[i] - z_m[0]))
            axes[1, 0].plot(freq / 1e6, spec0 * decay / scale, color=color, lw=1.1, ls="--")
    axes[1, 0].set_xlim(1.0, 10.0)
    axes[1, 0].set_xlabel("frequency (MHz)")
    axes[1, 0].set_ylabel("spectrum / first-sensor peak")
    axes[1, 0].set_title("spectra; dashed = analytic decay")

    peak_l = np.max(np.abs(lossless), axis=1)
    peak_a = np.max(np.abs(absorbing), axis=1)
    axes[2, 0].plot(x_mm, peak_l / peak_l[0], "o-", color="0.5", label="lossless")
    axes[2, 0].plot(x_mm, peak_a / peak_a[0], "o-", color="C0", label="absorbing")
    axes[2, 0].plot(x_mm, np.exp(-alpha_np_m(F0) * (z_m - z_m[0])), "k--", lw=1.2, label=r"$e^{-\alpha(f_0)\Delta z}$")
    axes[2, 0].set_xlabel("distance from source (mm)")
    axes[2, 0].set_ylabel("peak / first sensor")
    axes[2, 0].legend(fontsize=13, frameon=False)

    centroid = []
    for i in range(len(DEPTHS)):
        weight = spec[i] ** 2
        centroid.append(np.sum(freq * weight) / np.sum(weight) / 1e6)
    axes[3, 0].plot(x_mm, centroid, "o-", color="C3")
    axes[3, 0].set_xlabel("distance from source (mm)")
    axes[3, 0].set_ylabel("spectral centroid (MHz)")
    axes[3, 0].set_title("centre frequency falls with depth")

    disp = fig.add_subplot(grid[4, 0])
    dz = (DEPTHS[-1] - DEPTHS[0]) * DX
    freq_l, c_l = phase_velocity(lossless[0], lossless[-1], dt, dz)
    freq_a, c_a = phase_velocity(absorbing[0], absorbing[-1], dt, dz)
    band = np.isfinite(c_a)
    disp.plot(freq_l / 1e6, c_l - C0, color="0.55", lw=1.6, label="lossless")
    disp.plot(freq_a / 1e6, c_a - C0, color="C0", lw=1.8, label="absorbing")
    disp.plot(freq_a[band] / 1e6, phase_speed(freq_a[band], Y) - C0, "k--", lw=1.3, label="Kramers–Kronig")
    disp.axhline(0.0, color="0.75", lw=0.8, zorder=0)
    disp.set_xlim(freq_a[band][0] / 1e6, freq_a[band][-1] / 1e6)
    disp.set_xlabel("frequency (MHz)")
    disp.set_ylabel(r"$c(f)-c_0$ (m/s)")
    disp.set_title("dispersion curve: phase velocity vs frequency")
    disp.legend(fontsize=13, frameon=False, loc="upper left")

    out = HERE / "absorption_pulse.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)
    return out


def save_fourier(lossless, absorbing, dt, t):
    """Spectrograms and the dispersive phase residual behind the dispersion curve."""
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14})
    z_m = (np.array(DEPTHS) - SRC) * DX
    x_mm = z_m * 1e3
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(DEPTHS)))
    specs = []
    for i in range(len(DEPTHS)):
        arrival = t[np.argmax(np.abs(absorbing[i]))]
        # Only the plotted window, plus the STFT half-window, so a few-sample hop stays cheap.
        half = 0.9e-6 + 0.8e-6
        i0 = max(0, int((arrival - half) / dt))
        i1 = min(absorbing.shape[-1], int((arrival + half) / dt) + 1)
        freq, time, mag = stft(absorbing[i, i0:i1], dt)
        specs.append((freq, time + i0 * dt, mag))
    peak_db = max(20 * np.log10(np.maximum(mag.max(), 1e-30)) for _, _, mag in specs)
    fig = plt.figure(figsize=(6.4, 15.6), constrained_layout=True)
    grid = fig.add_gridspec(5, 2, width_ratios=[1, 0.045], height_ratios=[1, 1, 1, 1, 1.45])
    image = None
    for i, (freq, time, mag) in enumerate(specs):
        ax = fig.add_subplot(grid[i, 0])
        arrival = t[np.argmax(np.abs(absorbing[i]))]
        time_us = (time - arrival) * 1e6
        keep_t = (time_us >= -0.75) & (time_us <= 0.75)
        keep_f = (freq >= 0.8e6) & (freq <= 10.2e6)
        db = 20 * np.log10(np.maximum(mag[np.ix_(keep_f, keep_t)], 1e-30)) - peak_db
        tt, ff = np.meshgrid(time_us[keep_t], freq[keep_f] / 1e6)
        image = ax.pcolormesh(tt, ff, db, shading="gouraud", cmap="magma", vmin=-40, vmax=0)
        weight = mag[keep_f][:, keep_t] ** 2
        energy = weight.sum(axis=0)
        loud = energy > 0.08 * energy.max()
        centroid = np.full(keep_t.sum(), np.nan)
        centroid[loud] = (freq[keep_f, None] * weight[:, loud]).sum(axis=0) / energy[loud] / 1e6
        ax.plot(time_us[keep_t], centroid, color="w", lw=0.9)
        ax.set_xlim(-0.7, 0.7)
        ax.set_ylim(1.0, 10.0)
        ax.set_ylabel("frequency (MHz)")
        ax.set_title(rf"spectrogram, $z={x_mm[i]:.1f}\,\mathrm{{mm}}$")
        if i < len(DEPTHS) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("time from arrival (µs)")
    fig.colorbar(image, cax=fig.add_subplot(grid[:4, 1]), label="level (dB re peak)")

    phase = fig.add_subplot(grid[4, :])
    for i, color in enumerate(colors):
        dz = z_m[i] - z_m[0]
        if dz == 0:
            continue
        freq, dphi_l, loud_l = phase_delay(lossless[0], lossless[i], dt, dz)
        _, dphi_a, loud_a = phase_delay(absorbing[0], absorbing[i], dt, dz)
        travel = 2 * np.pi * freq * dz / C0
        residual_l = np.where(loud_l, dphi_l - travel, np.nan)
        residual_a = np.where(loud_a, dphi_a - travel, np.nan)
        kk = 2 * np.pi * freq * dz * (1 / phase_speed(freq, Y) - 1 / C0)
        phase.plot(freq / 1e6, residual_l, color="0.45", lw=1.4, ls=":")
        phase.plot(freq / 1e6, residual_a, color=color, lw=1.8, label=rf"$\Delta z={dz * 1e3:.1f}\,\mathrm{{mm}}$")
        phase.plot(freq[loud_a] / 1e6, kk[loud_a], color="k", lw=1.1, ls="--")
    phase.axhline(0.0, color="0.75", lw=0.8, zorder=0)
    phase.set_xlim(1.2, 8.5)
    phase.set_xlabel("frequency (MHz)")
    phase.set_ylabel("phase residual (rad)")
    phase.set_title("phase residual after removing $2\\pi f\\Delta z/c_0$")
    phase.plot([], [], color="0.45", lw=1.4, ls=":", label="lossless")
    phase.plot([], [], color="k", lw=1.1, ls="--", label="Kramers–Kronig")
    phase.legend(fontsize=13, frameon=False, loc="lower left")
    out = HERE / "absorption_fourier.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)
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
    print(save_fourier(lossless, absorbing, dt, t))
    field_l, _, _ = simulate(False, record_line=True)
    field_a, _, _ = simulate(True, record_line=True)
    for path in save_pulse_gif(field_l, field_a, dt):
        print(path)
    print(save_power_law())


if __name__ == "__main__":
    main()
