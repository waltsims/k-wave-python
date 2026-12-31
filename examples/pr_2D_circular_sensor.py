"""
2D Time Reversal Reconstruction For A Circular Sensor Example

A photoacoustic wave is recorded on a 270-degree Cartesian arc and reconstructed
by time reversal. Replaying the recorded traces backwards in time re-creates the
initial pressure because the lossless wave equation is time-reversible. A second
reconstruction interpolates the same traces onto a continuous circle. The
reconstruction grid is finer than the forward grid so the two discretizations differ.
"""

import numpy as np

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder import kspaceFirstOrder
from kwave.utils.conversion import cart2grid
from kwave.utils.filters import smooth
from kwave.utils.interp import interp_cart_data
from kwave.utils.mapgen import make_cart_circle, make_circle, make_disc
from kwave.utils.signals import add_noise, reorder_binary_sensor_data


def setup():
    nx = ny = 216
    kgrid = kWaveGrid(Vector([nx, ny]), Vector([10e-3 / nx, 10e-3 / ny]))
    medium = kWaveMedium(sound_speed=1500.0)
    kgrid.makeTime(medium.sound_speed)
    source = kSource()
    source.p0 = smooth(
        2.0 * make_disc(Vector([nx, ny]), Vector([80, 100]), 8) + make_disc(Vector([nx, ny]), Vector([140, 120]), 5),
        restore_max=True,
    )
    return kgrid, medium, source


def time_reversal(kgrid, medium, mask, traces, backend, device, quiet):
    source = kSource()
    source.p_mask = mask
    source.p = np.flip(traces, axis=1)
    source.p_mode = "dirichlet"
    sensor = kSensor(mask=mask, record=["p_final"])
    return np.asarray(
        kspaceFirstOrder(
            kgrid, medium, source, sensor, backend=backend, device=device, pml_inside=False, pml_size=20, smooth_p0=False, quiet=quiet
        )["p_final"]
    )


def run(backend="python", device="cpu", quiet=True):
    kgrid, medium, source = setup()
    radius, angle = 4.5e-3, 1.5 * np.pi
    cart_mask = make_cart_circle(radius, 70, Vector([0, 0]), angle)
    sensor = kSensor(mask=cart_mask, record=["p"])
    sensor_data = np.asarray(
        kspaceFirstOrder(
            kgrid, medium, source, sensor, backend=backend, device=device, pml_inside=False, pml_size=20, smooth_p0=False, quiet=quiet
        )["p"]
    )
    if backend == "cpp":
        # C++ records on the nearest grid points, in C-order of that binary mask.
        _, _, reorder_index = cart2grid(kgrid, cart_mask, order="C")
        sensor_data = reorder_binary_sensor_data(sensor_data, reorder_index)
    sensor_data = add_noise(sensor_data, 40, "peak")

    nx = ny = 300
    kgrid_recon = kWaveGrid(Vector([nx, ny]), Vector([10e-3 / nx, 10e-3 / ny]))
    kgrid_recon.setTime(kgrid.Nt, kgrid.dt)
    binary_mask, _, reorder_index = cart2grid(kgrid_recon, cart_mask, order="C")
    point_data = sensor_data[np.squeeze(reorder_index).astype(int) - 1]
    p0_recon = time_reversal(kgrid_recon, medium, binary_mask, point_data, backend, device, quiet)

    circle = make_circle(Vector([nx, ny]), Vector([0, 0]), round(radius / kgrid_recon.dx), angle).astype(bool)
    interp_data = interp_cart_data(kgrid_recon, sensor_data, cart_mask, circle)
    p0_recon_interp = time_reversal(kgrid_recon, medium, circle, interp_data, backend, device, quiet)
    return source.p0, sensor_data, p0_recon, p0_recon_interp


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    p0, sensor_data, p0_recon, p0_recon_interp = run(quiet=False)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    axes[0].imshow(p0, cmap="RdBu_r")
    axes[0].set_title("Initial Pressure")
    axes[1].imshow(sensor_data, aspect="auto", cmap="RdBu_r")
    axes[1].set_title("Sensor Data")
    axes[2].imshow(p0_recon, cmap="RdBu_r")
    axes[2].set_title("Point Reconstruction")
    axes[3].imshow(p0_recon_interp, cmap="RdBu_r")
    axes[3].set_title("Interpolated Reconstruction")
    fig.tight_layout()
    plt.show()
