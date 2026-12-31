"""
2D Time Reversal Reconstruction For A Circular Sensor Example

Ported from: k-Wave/examples/example_pr_2D_TR_circular_sensor.m

Simulates a photoacoustic wave-field recorded over a 270-degree Cartesian
circular sensor, then reconstructs the initial pressure by time reversal.
A second reconstruction interpolates the same data onto a continuous binary
circle with interp_cart_data. The reconstruction grid is finer than the
forward grid to avoid the inverse crime.
"""

# %%
import os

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
from kwave.utils.io import load_image
from kwave.utils.mapgen import make_cart_circle, make_circle
from kwave.utils.matrix import resize
from kwave.utils.signals import add_noise, reorder_binary_sensor_data

_IMAGE_FILENAME = "EXAMPLE_source_two.bmp"
_REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
SENSOR_RADIUS = 4.5e-3
SENSOR_ANGLE = 3.0 * np.pi / 2.0
NUM_SENSOR_POINTS = 70


def _find_image():
    path = os.path.join(_REPO_ROOT, "tests", _IMAGE_FILENAME)
    if os.path.isfile(path):
        return path
    raise FileNotFoundError(f"Cannot find {_IMAGE_FILENAME} at {path}")


# %%
def setup():
    """Set up the forward grid, homogeneous medium, and image source."""
    pml_size = 20
    nx = 256 - 2 * pml_size
    ny = 256 - 2 * pml_size
    dx = 10e-3 / nx
    dy = 10e-3 / ny
    kgrid = kWaveGrid(Vector([nx, ny]), Vector([dx, dy]))

    medium = kWaveMedium(sound_speed=1500.0)
    kgrid.makeTime(medium.sound_speed)

    p0 = 2.0 * load_image(_find_image(), is_gray=True)
    source = kSource()
    source.p0 = smooth(resize(p0, [nx, ny]), restore_max=True)
    return kgrid, medium, source


def cart_sensor_mask():
    return make_cart_circle(SENSOR_RADIUS, NUM_SENSOR_POINTS, Vector([0, 0]), SENSOR_ANGLE)


# %%
def run(backend="python", device="cpu", quiet=True):
    """Record on the Cartesian arc, then reconstruct with point and interpolated masks."""
    kgrid, medium, source = setup()
    mask = cart_sensor_mask()
    sensor = kSensor(mask=mask, record=["p"])
    sensor_data = np.asarray(
        kspaceFirstOrder(
            kgrid,
            medium,
            source,
            sensor,
            backend=backend,
            device=device,
            pml_inside=False,
            pml_size=20,
            smooth_p0=False,
            quiet=quiet,
        )["p"]
    )
    if backend == "cpp":
        _, _, reorder_index = cart2grid(kgrid, mask, order="C")
        sensor_data = reorder_binary_sensor_data(sensor_data, reorder_index)
    sensor_data = add_noise(sensor_data, 40, "peak")

    nx = ny = 300
    dx = dy = 10e-3 / nx
    kgrid_recon = kWaveGrid(Vector([nx, ny]), Vector([dx, dy]))
    kgrid_recon.setTime(kgrid.Nt, kgrid.dt)

    binary_mask, _, reorder_index = cart2grid(kgrid_recon, mask, order="C")
    point_data = sensor_data[np.squeeze(reorder_index).astype(int) - 1]
    tr_source = kSource()
    tr_source.p_mask = binary_mask
    tr_source.p = np.flip(point_data, axis=1)
    tr_source.p_mode = "dirichlet"
    p0_recon = np.asarray(
        kspaceFirstOrder(
            kgrid_recon,
            medium,
            tr_source,
            kSensor(mask=binary_mask, record=["p_final"]),
            backend=backend,
            device=device,
            pml_inside=False,
            pml_size=20,
            smooth_p0=False,
            quiet=quiet,
        )["p_final"]
    )

    radius_grid = round(SENSOR_RADIUS / kgrid_recon.dx)
    circle_mask = make_circle(Vector([nx, ny]), Vector([0, 0]), radius_grid, SENSOR_ANGLE).astype(bool)
    interp_data = interp_cart_data(kgrid_recon, sensor_data, mask, circle_mask)
    tr_source = kSource()
    tr_source.p_mask = circle_mask
    tr_source.p = np.flip(interp_data, axis=1)
    tr_source.p_mode = "dirichlet"
    p0_recon_interp = np.asarray(
        kspaceFirstOrder(
            kgrid_recon,
            medium,
            tr_source,
            kSensor(mask=circle_mask, record=["p_final"]),
            backend=backend,
            device=device,
            pml_inside=False,
            pml_size=20,
            smooth_p0=False,
            quiet=quiet,
        )["p_final"]
    )

    return {
        "kgrid": kgrid,
        "kgrid_recon": kgrid_recon,
        "p0": np.asarray(source.p0),
        "sensor_data": sensor_data,
        "p0_recon": p0_recon,
        "p0_recon_interp": p0_recon_interp,
    }


# %%
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    result = run(quiet=False)
    kgrid, kgrid_recon, p0 = result["kgrid"], result["kgrid_recon"], result["p0"]
    extent = [kgrid.y_vec[0] * 1e3, kgrid.y_vec[-1] * 1e3, kgrid.x_vec[-1] * 1e3, kgrid.x_vec[0] * 1e3]
    recon_extent = [
        kgrid_recon.y_vec[0] * 1e3,
        kgrid_recon.y_vec[-1] * 1e3,
        kgrid_recon.x_vec[-1] * 1e3,
        kgrid_recon.x_vec[0] * 1e3,
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes[0, 0].imshow(p0, extent=extent, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[0, 0].scatter(cart_sensor_mask()[1] * 1e3, cart_sensor_mask()[0] * 1e3, c="k", s=8)
    axes[0, 0].set_title("Initial Pressure And Sensor")
    axes[0, 1].imshow(result["sensor_data"], aspect="auto", vmin=-1, vmax=1, cmap="RdBu_r")
    axes[0, 1].set_title("Sensor Data")
    axes[0, 1].set_xlabel("Time Step")
    axes[0, 1].set_ylabel("Sensor Position")
    axes[1, 0].imshow(result["p0_recon"], extent=recon_extent, cmap="RdBu_r")
    axes[1, 0].set_title("Point Reconstruction")
    axes[1, 1].imshow(result["p0_recon_interp"], extent=recon_extent, cmap="RdBu_r")
    axes[1, 1].set_title("Interpolated Reconstruction")
    for ax in axes.ravel():
        ax.set_xlabel("y-position [mm]")
        ax.set_ylabel("x-position [mm]")
    fig.tight_layout()

    slice_pos = 4.5e-3
    i = int(round(slice_pos / kgrid.dx))
    j = int(round(slice_pos / kgrid_recon.dx))
    fig, ax = plt.subplots()
    ax.plot(np.squeeze(kgrid.y_vec) * 1e3, p0[i, :], "k--", label="Initial Pressure")
    ax.plot(np.squeeze(kgrid_recon.y_vec) * 1e3, result["p0_recon"][j, :], "r-", label="Point Reconstruction")
    ax.plot(
        np.squeeze(kgrid_recon.y_vec) * 1e3,
        result["p0_recon_interp"][j, :],
        "b-",
        label="Interpolated Reconstruction",
    )
    ax.set_xlabel("y-position [mm]")
    ax.set_ylabel("Pressure")
    ax.set_ylim(0, 2.1)
    ax.legend()
    plt.show()
