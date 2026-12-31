import pytest

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.kmedium import kWaveMedium
from kwave.ksensor import kSensor
from kwave.ksource import kSource
from kwave.kspaceFirstOrder2D import kspace_first_order_2d_gpu, kspaceFirstOrder2DC
from kwave.options.simulation_execution_options import SimulationExecutionOptions
from kwave.options.simulation_options import SimulationOptions
from kwave.utils.mapgen import make_cart_circle, make_disc
from kwave.utils.pml import get_optimal_pml_size


def test_get_optimal_pml_size_1d():
    # size of the computational grid
    nx = 64  # number of grid points in the x (row) direction
    x = 1e-3  # size of the domain in the x direction [m]
    dx = x / nx  # grid point spacing in the x direction [m]

    # time array
    dt = 2e-9  # [s]
    t_end = 300e-9  # [s]
    # create the computational grid
    kgrid = kWaveGrid(nx, dx)

    # create the time array
    kgrid.setTime(round(t_end / dt) + 1, dt)

    assert 32 == get_optimal_pml_size(kgrid)
    pass


def test_get_optimal_pml_size_2D():
    # size of the computational grid
    nx = 64  # number of grid points in the x (row) direction
    x = 1e-3  # size of the domain in the x direction [m]
    dx = x / nx  # grid point spacing in the x direction [m]

    # time array
    dt = 2e-9  # [s]
    t_end = 300e-9  # [s]
    # create the computational grid
    kgrid = kWaveGrid([nx, nx], [dx, dx])

    # create the time array
    kgrid.setTime(round(t_end / dt) + 1, dt)

    assert (32 == get_optimal_pml_size(kgrid)).all()
    pass


def test_get_optimal_pml_size_3D():
    # size of the computational grid
    nx = 64  # number of grid points in the x (row) direction
    x = 1e-3  # size of the domain in the x direction [m]
    dx = x / nx  # grid point spacing in the x direction [m]

    # time array
    dt = 2e-9  # [s]
    t_end = 300e-9  # [s]
    # create the computational grid
    kgrid = kWaveGrid([nx, nx, nx], [dx, dx, dx])

    # create the time array
    kgrid.setTime(round(t_end / dt) + 1, dt)

    assert (32 == get_optimal_pml_size(kgrid)).all()


@pytest.mark.parametrize(
    "grid_size, pml_range, expected_wswa, expected_wsws",
    [
        ([96, 112], [6, 20], [16, 16], [16, 17]),
        ([64, 72], [2, 10], [4, 9], [4, 10]),
        ([65, 70], [1, 8], [8, 2], [8, 3]),
    ],
)
def test_get_optimal_pml_size_axisymmetric_modes(grid_size, pml_range, expected_wswa, expected_wsws):
    assert get_optimal_pml_size(grid_size, pml_range, axisymmetric="WSWA").tolist() == expected_wswa
    assert get_optimal_pml_size(grid_size, pml_range, axisymmetric="WSWS").tolist() == expected_wsws


@pytest.mark.parametrize(
    "mode, expected",
    [("WSWA-FFT", [16, 16]), ("WSWS-FFT", [16, 17])],
)
def test_get_optimal_pml_size_axisymmetric_fft_suffix_modes(mode, expected):
    assert get_optimal_pml_size([96, 112], [6, 20], axisymmetric=mode).tolist() == expected


def test_get_optimal_pml_size_axisymmetric_does_not_change_regular_mode():
    assert get_optimal_pml_size([96, 112], [6, 20]).tolist() == [16, 8]


def test_get_optimal_pml_size_invalid_axisymmetric_string():
    with pytest.raises(AssertionError):
        get_optimal_pml_size([96, 112], axisymmetric="ABCD")


def test_get_optimal_pml_size_axisymmetric_requires_2d():
    with pytest.raises(ValueError):
        get_optimal_pml_size([96, 112, 64], axisymmetric="WSWA")


def test_pml_sizes_2d():
    nx = 128  # number of grid points in the x (row) direction
    x = 128e-3  # size of the domain in the x direction [m]
    dx = x / nx  # grid point spacing in the x direction [m]
    ny = 132  # number of grid points in the y (column) direction
    y = 132e-3  # size of the domain in the y direction [m]
    dy = y / ny  # grid point spacing in the y direction [m]

    grid_size = Vector([nx, ny])  # [grid points]
    grid_spacing = Vector([dx, dy])  # [m]

    # time array
    dt = 2e-9  # [s]
    t_end = 300e-9  # [s]
    # create the computational grid
    kgrid = kWaveGrid(grid_size, grid_spacing)
    # create the time array
    kgrid.setTime(round(t_end / dt) + 1, dt)

    medium = kWaveMedium(sound_speed=1500, alpha_coeff=0.75, alpha_power=1.5)

    # create initial pressure distribution using make_disc
    disc_magnitude = 5  # [Pa]
    disc_pos = Vector([50, 50])  # [grid points]
    disc_radius = 8  # [grid points]
    disc_1 = disc_magnitude * make_disc(grid_size, disc_pos, disc_radius)

    disc_magnitude = 3  # [Pa]
    disc_pos = Vector([80, 60])  # [grid points]
    disc_radius = 5  # [grid points]
    disc_2 = disc_magnitude * make_disc(grid_size, disc_pos, disc_radius)

    source = kSource()
    source.p0 = disc_1 + disc_2

    # define a centered circular sensor
    sensor_radius = 4e-3  # [m]
    num_sensor_points = 50
    sensor_mask = make_cart_circle(sensor_radius, num_sensor_points)
    sensor = kSensor(sensor_mask)

    # these tests passes a list with three entries for the sizes of the pml
    # but to a 2d simulation, and so raises an error.
    with pytest.raises(ValueError):
        simulation_options = SimulationOptions(pml_size=[18, 18, 18])
        _ = kspace_first_order_2d_gpu(
            medium=medium,
            kgrid=kgrid,
            source=source,
            sensor=sensor,
            simulation_options=simulation_options,
            execution_options=SimulationExecutionOptions(),
        )

    with pytest.raises(ValueError):
        simulation_options = SimulationOptions(pml_size=[18, 18, 18])
        _ = kspaceFirstOrder2DC(
            medium=medium,
            kgrid=kgrid,
            source=source,
            sensor=sensor,
            simulation_options=simulation_options,
            execution_options=SimulationExecutionOptions(),
        )

    pml_size: int = 19
    simulation_options = SimulationOptions(pml_size=pml_size)
    options = SimulationOptions.option_factory(kgrid, simulation_options)
    assert (options.pml_x_size == pml_size) and (options.pml_y_size == pml_size), "pml sizes incorrect when passing int"

    pml_sizes = [21, 22]
    simulation_options = SimulationOptions(pml_size=pml_sizes)
    options = SimulationOptions.option_factory(kgrid, simulation_options)
    assert (options.pml_x_size == pml_sizes[0]) and (options.pml_y_size == pml_sizes[1]), "pml sizes incorrect when passing list"

    pml_sizes = None
    pml_default: int = 20
    simulation_options = SimulationOptions()
    options = SimulationOptions.option_factory(kgrid, simulation_options)
    assert (options.pml_x_size == pml_default) and (options.pml_y_size == pml_default), "pml sizes incorrect when not defining sizes"
