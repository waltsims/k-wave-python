import logging
import time
from dataclasses import dataclass, fields
from math import ceil
from typing import Optional

import numpy as np
import numpy.linalg as linalg
from numpy import arcsin, array, cos, pi, size
from scipy.sparse import csr_matrix

from kwave.data import Vector
from kwave.kgrid import kWaveGrid
from kwave.utils.conversion import fortran_flat_index, grid_coords, grid_shape, nearest_grid_index, reorder_flat_index
from kwave.utils.interp import get_delta_bli
from kwave.utils.mapgen import make_cart_arc, make_cart_bowl, make_cart_disc, make_cart_rect, make_cart_spherical_segment, trim_cart_points
from kwave.utils.math import make_affine, sinc

_DEFAULT_ORDER = object()  # sentinel for detecting implicit default order="F"


@dataclass(eq=False)
class Element:
    group_id: int
    type: str
    dim: int
    active: bool
    measure: float

    label: Optional[str] = None
    group_type: Optional[str] = None
    element_number: Optional[int] = None

    inner_diameter: Optional[float] = None
    outer_diameter: Optional[float] = None
    diameter: Optional[float] = None

    radius_of_curvature: Optional[float] = None
    position: Optional[np.ndarray] = None
    focus_position: Optional[np.ndarray] = None

    # custom element
    integration_points: Optional[np.ndarray] = None

    length: Optional[float] = None
    width: Optional[float] = None
    orientation: Optional[np.ndarray] = None

    start_point: Optional[np.ndarray] = None
    end_point: Optional[np.ndarray] = None

    def __post_init__(self):
        """
        Useful for consistency in tests where expected Matlab values can come in various types
        Returns:
            None
        """
        if self.position is not None:
            self.position = np.array(self.position, dtype=float)
        if self.focus_position is not None:
            self.focus_position = np.array(self.focus_position, dtype=float)
        self.active = bool(self.active)

        if self.inner_diameter:
            self.inner_diameter = float(self.inner_diameter)

        if self.outer_diameter:
            self.outer_diameter = float(self.outer_diameter)

        if self.diameter:
            self.diameter = float(self.diameter)

        if self.orientation is not None:
            self.orientation = np.array(self.orientation, dtype=float)

        if self.start_point is not None:
            if not (isinstance(self.start_point, list) or isinstance(self.start_point, np.ndarray)):
                self.start_point = [self.start_point]
            self.start_point = np.array(self.start_point, dtype=float)

        if self.end_point is not None:
            if not (isinstance(self.end_point, list) or isinstance(self.end_point, np.ndarray)):
                self.end_point = [self.end_point]
            self.end_point = np.array(self.end_point, dtype=float)

        self.measure = float(self.measure)

    def __eq__(self, other):
        """Equality operator that handles all fields but specifically numpy
        arrays.

        :param other: an instance of Element
        :raises TypeError: when other object is not an instance of Element
        :return: bool
        """
        if not isinstance(other, type(self)):
            raise TypeError(f"{other} with {type(other)} is not of type Element")

        for field in fields(self):
            self_attr = getattr(self, field.name)
            other_attr = getattr(other, field.name)
            if isinstance(self_attr, np.ndarray):
                if not np.array_equal(self_attr, other_attr):
                    return False
            else:
                if self_attr != other_attr:
                    return False
        return True

    def is_approximately_equal(self, other: "Element", rtol=1e-05, atol=1e-08, equal_nan=False):
        """
        Compares 2 Elements for approximate equality.

        Numerical fields, including arrays, are compared using numpy.allclose
        with the specified relative and absolute tolerances.

        Non-numerical fields must have exact equality.

        Therefore, should this method returns false, it could be due to
        variations in numerical fields outside of atol and rtol, OR due to
        non-numerical properties differing.

        This differs from the __eq__ method which requires a perfect
        match between all fields.

        :param other: an instance of Element
        :param rtol: The relative tolerance parameter, defaults to 1e-05
        :param atol: The absolute tolerance parameter, defaults to 1e-08
        :param equal_nan: Whether to compare NaN's as equal, defaults to False
        :raises TypeError: when other object is not an instance of Element
        :return: bool
        """
        if not isinstance(other, type(self)):
            raise TypeError(f"{other} with {type(other)} is not of type Element")

        for field in fields(self):
            self_attr = getattr(self, field.name)
            other_attr = getattr(other, field.name)
            if isinstance(self_attr, (int, float, np.ndarray)):
                if not np.allclose(self_attr, other_attr, rtol=rtol, atol=atol, equal_nan=equal_nan):
                    return False
            else:
                if self_attr != other_attr:
                    return False
        return True


class kWaveArray(object):
    def __init__(
        self,
        axisymmetric: bool = False,
        bli_tolerance: float = 0.05,
        bli_type: str = "sinc",
        single_precision: bool = False,
        upsampling_rate: int = 10,
    ):
        assert 0 <= bli_tolerance <= 1
        assert bli_type in ["exact", "sinc"]

        self.axisymmetric = axisymmetric
        self.bli_tolerance = bli_tolerance
        self.bli_type = bli_type
        self.single_precision = single_precision
        self.upsampling_rate = upsampling_rate

        self.elements = []
        self.number_elements = 0
        self.number_groups = 0
        self.dim = 0
        self.array_transformation = []

        self.use_spiral_disc_points = 0
        self.num_arc_plot_points = 100
        self.element_plot_colour = np.array([0, 158, 194], dtype=float) / 255

    def add_annular_array(self, position, radius, diameters, focus_pos):
        assert isinstance(position, (list, tuple)), "'position' must be list or tuple"
        assert isinstance(radius, (int, float)), "'radius' must be an integer or float"
        assert isinstance(diameters, (list, tuple)), "'diameters' must be list or tuple"
        assert isinstance(focus_pos, (list, tuple)), "'focus_pos' must be list or tuple"
        assert len(position) == 3, "'position' must have 3 elements"
        assert len(focus_pos) == 3, "'focus_pos' must have 3 elements"
        assert all(len(i) == 2 for i in diameters), "'diameters' must be a list of lists, each with 2 elements"

        if self.number_elements == 0:
            self.dim = 3

        if self.dim != 3:
            raise ValueError(f"3D annular array cannot be added to an array with {self.dim}D elements.")

        annular_array_num_el = size(diameters, 0)

        self.number_groups += 1

        for el_ind in range(annular_array_num_el):
            self.number_elements += 1

            varphi_min = arcsin(diameters[el_ind][0] / (2 * radius))
            varphi_max = arcsin(diameters[el_ind][1] / (2 * radius))

            area = 2 * pi * radius**2 * (1 - cos(varphi_max)) - 2 * pi * radius**2 * (1 - cos(varphi_min))

            element = Element(
                group_id=self.number_groups,
                group_type="annular_array",
                element_number=el_ind + 1,
                type="annulus",
                dim=2,
                position=array(position),
                radius_of_curvature=radius,
                inner_diameter=diameters[el_ind][0],
                outer_diameter=diameters[el_ind][1],
                focus_position=array(focus_pos),
                active=True,
                measure=area,
            )
            self.elements.append(element)

    def add_annular_element(self, position, radius, diameters, focus_pos):
        assert isinstance(position, (list, tuple)), "'position' must be list or tuple"
        assert isinstance(radius, (int, float)), "'radius' must be an integer or float"
        assert isinstance(diameters, (list, tuple)), "'diameters' must be list or tuple"
        assert isinstance(focus_pos, (list, tuple)), "'focus_pos' must be list or tuple"
        assert len(position) == 3, "'position' must have 3 elements"
        assert len(focus_pos) == 3, "'focus_pos' must have 3 elements"
        assert len(diameters) == 2, "'diameters' must have 2 elements"

        if self.number_elements == 0:
            self.dim = 3

        if self.dim != 3:
            raise ValueError(f"3D annular array cannot be added to an array with {self.dim}D elements.")

        self.number_elements += 1

        varphi_min = arcsin(diameters[0] / (2 * radius))
        varphi_max = arcsin(diameters[1] / (2 * radius))

        area = 2 * pi * radius**2 * (1 - cos(varphi_max)) - 2 * pi * radius**2 * (1 - cos(varphi_min))

        self.elements.append(
            Element(
                group_id=0,
                type="annulus",
                dim=2,
                position=array(position),
                radius_of_curvature=radius,
                inner_diameter=diameters[0],
                outer_diameter=diameters[1],
                focus_position=array(focus_pos),
                active=True,
                measure=area,
            )
        )

    def add_bowl_element(self, position, radius, diameter, focus_pos):
        assert isinstance(position, (list, tuple)), "'position' must be list or tuple"
        assert isinstance(radius, (int, float)), "'radius' must be an integer or float"
        assert isinstance(diameter, (int, float)), "'diameter' must be an integer or float"
        assert isinstance(focus_pos, (list, tuple)), "'focus_pos' must be list or tuple"
        assert len(position) == 3, "'position' must have 3 elements"
        assert len(focus_pos) == 3, "'focus_pos' must have 3 elements"

        if self.number_elements == 0:
            self.dim = 3

        if self.dim != 3:
            raise ValueError(f"3D bowl element cannot be added to an array with {self.dim}D elements.")

        self.number_elements += 1

        varphi_max = arcsin(diameter / (2 * radius))

        area = 2 * pi * radius**2 * (1 - cos(varphi_max))

        self.elements.append(
            Element(
                group_id=0,
                type="bowl",
                dim=2,
                position=array(position),
                radius_of_curvature=radius,
                diameter=diameter,
                focus_position=array(focus_pos),
                active=True,
                measure=area,
            )
        )

    def add_custom_element(self, integration_points, measure, element_dim, label):
        assert isinstance(integration_points, (np.ndarray)), "'integration_points' must be a numpy array"
        assert isinstance(measure, (int, float)), "'measure' must be an integer or float"
        assert isinstance(element_dim, (int)) and element_dim in [
            1,
            2,
            3,
        ], "'element_dim' must be an integer and either 1, 2 or 3"
        assert isinstance(label, (str)), "'label' must be a string"

        # check the dimensionality of the integration points
        input_dim = integration_points.shape[0]
        if (input_dim < 1) or (input_dim > 3):
            raise ValueError("Input integration_points must be a 1 x N (in 1D), 2 x N (in 2D), or 3 x N (in 3D) array.")

        # check if this is the first element, and set the dimension
        if self.number_elements == 0:
            self.dim = input_dim

        # check that the element is being added to an array with the
        # correct dimensions
        if self.dim != input_dim:
            raise ValueError(f"{input_dim}D custom element cannot be added to an array with {self.dim}D elements.")

        self.number_elements += 1

        self.elements.append(
            Element(
                group_id=0,
                type="custom",
                dim=element_dim,
                label=label,
                integration_points=integration_points,
                active=True,
                measure=measure,
            )
        )

    def add_rect_element(self, position, Lx, Ly, theta):
        assert isinstance(position, (list, tuple)), "'position' must be a list or tuple"
        assert isinstance(Lx, (int, float)), "'Lx' must be an integer or float"
        assert isinstance(Ly, (int, float)), "'Ly' must be an integer or float"

        coord_dim = len(position)

        if coord_dim not in [2, 3]:
            raise ValueError("Input position for rectangular element must be specified as a 2 (2D) or 3 (3D) element array.")

        if coord_dim == 3:
            assert isinstance(theta, (Vector, list, tuple)) and len(theta) == 3, "'theta' must be a list or tuple of length 3"
        else:
            assert isinstance(theta, (int, float)), "'theta' must be an integer or float"

        if self.number_elements == 0:
            self.dim = coord_dim

        if self.dim != coord_dim:
            raise ValueError(f"{coord_dim}D rectangular element cannot be added to an array with {self.dim}D elements.")

        self.number_elements += 1

        area = Lx * Ly

        self.elements.append(
            Element(
                group_id=0,
                type="rect",
                dim=2,
                position=array(position),
                length=Lx,
                width=Ly,
                orientation=array(theta) if coord_dim == 3 else theta,
                active=True,
                measure=area,
            )
        )

    def add_arc_element(self, position, radius, diameter, focus_pos):
        assert isinstance(position, (list, tuple, Vector)), "'position' must be list, tuple or Vector"
        assert isinstance(radius, (int, float)), "'radius' must be an integer or float"
        assert isinstance(diameter, (int, float)), "'diameter' must be an integer or float"
        assert isinstance(focus_pos, (list, tuple, Vector)), "'focus_pos' must be list, tuple or Vector"
        assert len(position) == 2, "'position' must have 2 elements"
        assert len(focus_pos) == 2, "'focus_pos' must have 2 elements"

        if self.number_elements == 0:
            self.dim = 2

        if self.dim != 2:
            raise ValueError(f"2D arc element cannot be added to an array with {self.dim}D elements.")

        self.number_elements += 1

        varphi_max = arcsin(diameter / (2 * radius))

        length = 2 * radius * varphi_max

        self.elements.append(
            Element(
                group_id=0,
                type="arc",
                dim=1,
                position=array(position),
                radius_of_curvature=radius,
                diameter=diameter,
                focus_position=array(focus_pos),
                active=True,
                measure=length,
            )
        )

    def add_disc_element(self, position, diameter, focus_pos=None):
        assert isinstance(position, (list, tuple)), "'position' must be a list or tuple"
        assert isinstance(diameter, (int, float)), "'diameter' must be an integer or float"

        coord_dim = len(position)

        if coord_dim not in [2, 3]:
            raise ValueError("Input position for disc element must be specified as a 2 (2D) or 3 (3D) element array.")

        if coord_dim == 3:
            assert isinstance(focus_pos, (list, tuple)) and len(focus_pos) == 3, "'focus_pos' must be a list or tuple of length 3"
        else:
            focus_pos = []

        if self.number_elements == 0:
            self.dim = coord_dim

        if self.dim != coord_dim:
            raise ValueError(f"{coord_dim}D disc element cannot be added to an array with {self.dim}D elements.")

        self.number_elements += 1

        area = pi * (diameter / 2) ** 2

        self.elements.append(
            Element(
                group_id=0,
                type="disc",
                dim=2,
                position=array(position),
                diameter=diameter,
                focus_position=array(focus_pos),
                active=True,
                measure=area,
            )
        )

    def remove_element(self, element_num):
        if element_num > self.number_elements:
            raise ValueError(f"Cannot remove element {element_num} from array with {self.number_elements} elements.")

        self.elements.pop(element_num)

        self.number_elements -= 1

    def add_line_element(self, start_point, end_point):
        assert isinstance(start_point, (list, tuple)), "'start_point' must be a list or tuple"
        assert isinstance(end_point, (list, tuple)), "'end_point' must be a list or tuple"

        input_dim = len(start_point)

        if input_dim not in [1, 2, 3]:
            raise ValueError("Input start_point must have 1 (in 1D), 2 (in 2D), or 3 (in 3D) elements.")

        if input_dim != len(end_point):
            raise ValueError("Inputs start_point and end_point must have the same number of elements.")

        if self.number_elements == 0:
            self.dim = input_dim

        if self.dim != input_dim:
            raise ValueError(f"{input_dim}D line element cannot be added to an array with {self.dim}D elements.")

        self.number_elements += 1

        line_length = linalg.norm(array(end_point) - array(start_point))

        self.elements.append(
            Element(
                group_id=0,
                type="line",
                dim=1,
                start_point=array(start_point),
                end_point=array(end_point),
                active=True,
                measure=line_length,
            )
        )

    def get_element_grid_weights(self, kgrid, element_num):
        return self.get_off_grid_points(kgrid, element_num, False)

    def get_element_binary_mask(self, kgrid, element_num):
        return self.get_off_grid_points(kgrid, element_num, True)

    def get_array_grid_weights(self, kgrid):
        self.check_for_elements()

        if kgrid.Nz >= 1:
            grid_weights = np.zeros((kgrid.Nx, kgrid.Ny, kgrid.Nz))
        else:
            grid_weights = np.zeros((kgrid.Nx, kgrid.Ny))

        assert len(grid_weights.shape) == self.dim, "Grid weights shape must match kArray dimensions."

        for ind in range(self.number_elements):
            grid_weights += self.get_off_grid_points(kgrid, ind, False)

        assert len(grid_weights.shape) == self.dim, "Grid weights shape must match kArray dimensions."

        return grid_weights

    def get_array_binary_mask(self, kgrid):
        self.check_for_elements()

        mask = np.squeeze(np.zeros((kgrid.Nx, kgrid.Ny, max(kgrid.Nz, 1)), dtype=bool))

        for ind in range(self.number_elements):
            grid_weights = self.get_off_grid_points(kgrid, ind, True)
            mask = np.bitwise_or(np.squeeze(mask), grid_weights)

        return mask

    def check_for_elements(self):
        if self.number_elements == 0:
            raise ValueError("Cannot call method on an array with zero elements.")

    def affine(self, vec):
        if len(self.array_transformation) == 0:
            return vec

        # check vector is the correct length
        if self.dim != len(vec):
            raise ValueError("Input vector length must match the number of dimensions")

        # apply transformation
        vec = np.append(vec, [1])
        vec = np.matmul(self.array_transformation, vec)
        return vec[:-1]

    def get_off_grid_points(self, kgrid, element_num, mask_only):
        mask, flat_idx, values = self._element_bli(kgrid, element_num, mask_only=mask_only)
        if mask_only:
            return mask
        weights = np.zeros(mask.size, dtype=values.dtype)
        weights[flat_idx] = values
        return weights.reshape(mask.shape, order="F")

    def _element_points_and_scale(self, kgrid, element_num):
        # check the array has elements
        self.check_for_elements()

        # check inputs
        assert isinstance(kgrid, kWaveGrid)
        assert 0 <= element_num <= self.number_elements - 1

        # compute measure (length/area/volume) in grid squares (assuming dx = dy = dz)
        m_grid = self.elements[element_num].measure / (kgrid.dx) ** (self.elements[element_num].dim)

        # get number of integration points
        if self.elements[element_num].type == "custom":
            # assign number of integration points directly
            m_integration = self.elements[element_num].integration_points.shape[1]
        else:
            # compute the number of integration points using the upsampling rate
            m_integration = ceil(m_grid * self.upsampling_rate)

        # compute integration points covering element
        if self.elements[element_num].type == "annulus":
            # compute points using make_cart_spherical_segment
            integration_points = make_cart_spherical_segment(
                self.affine(self.elements[element_num].position),
                self.elements[element_num].radius_of_curvature,
                self.elements[element_num].inner_diameter,
                self.elements[element_num].outer_diameter,
                self.affine(self.elements[element_num].focus_position),
                m_integration,
            )

        elif self.elements[element_num].type == "arc":
            # compute points using make_cart_arc
            integration_points = make_cart_arc(
                self.affine(self.elements[element_num].position),
                self.elements[element_num].radius_of_curvature,
                self.elements[element_num].diameter,
                self.affine(self.elements[element_num].focus_position),
                m_integration,
            )

        elif self.elements[element_num].type == "bowl":
            # compute points using make_cart_bowl
            integration_points = make_cart_bowl(
                self.affine(self.elements[element_num].position),
                self.elements[element_num].radius_of_curvature,
                self.elements[element_num].diameter,
                self.affine(self.elements[element_num].focus_position),
                m_integration,
            )

        elif self.elements[element_num].type == "custom":
            # directly assign integration points
            integration_points = self.elements[element_num].integration_points

        elif self.elements[element_num].type == "disc":
            # compute points using make_cart_disc
            integration_points = make_cart_disc(
                self.affine(self.elements[element_num].position),
                self.elements[element_num].diameter / 2,
                self.affine(self.elements[element_num].focus_position),
                m_integration,
                False,
                self.use_spiral_disc_points,
            )

        elif self.elements[element_num].type == "rect":
            # compute points using make_cart_rect
            integration_points = make_cart_rect(
                self.affine(self.elements[element_num].position),
                self.elements[element_num].length,
                self.elements[element_num].width,
                self.elements[element_num].orientation,
                m_integration,
            )

        elif self.elements[element_num].type == "line":
            # get distance between points in each dimension
            d = (self.elements[element_num].end_point - self.elements[element_num].start_point) / m_integration

            # compute a set of uniformly spaced Cartesian points
            # covering the line using linspace, where the end
            # points are offset by half the point spacing
            if self.dim == 1:
                integration_points = np.linspace(
                    self.elements[element_num].start_point + d[0] / 2,
                    self.elements[element_num].end_point - d[0] / 2,
                    m_integration,
                )
            elif self.dim == 2:
                px = np.linspace(
                    self.elements[element_num].start_point[0] + d[0] / 2,
                    self.elements[element_num].end_point[0] - d[0] / 2,
                    m_integration,
                )
                py = np.linspace(
                    self.elements[element_num].start_point[1] + d[1] / 2,
                    self.elements[element_num].end_point[1] - d[1] / 2,
                    m_integration,
                )
                integration_points = np.array([px, py])
            elif self.dim == 3:
                px = np.linspace(
                    self.elements[element_num].start_point[0] + d[0] / 2,
                    self.elements[element_num].end_point[0] - d[0] / 2,
                    m_integration,
                )
                py = np.linspace(
                    self.elements[element_num].start_point[1] + d[1] / 2,
                    self.elements[element_num].end_point[1] - d[1] / 2,
                    m_integration,
                )
                pz = np.linspace(
                    self.elements[element_num].start_point[2] + d[2] / 2,
                    self.elements[element_num].end_point[2] - d[2] / 2,
                    m_integration,
                )
                integration_points = np.array([px, py, pz])

        else:
            raise ValueError(f"{self.elements[element_num].type} is not a valid array element type.")

        # recompute actual number of points
        m_integration = integration_points.shape[1]
        return integration_points, m_grid / m_integration

    def _element_bli(self, kgrid, element_num, mask_only=False):
        """Sparse BLI mask and Fortran-order weights for one array element."""
        points, scale = self._element_points_and_scale(kgrid, element_num)
        # Axisymmetric arrays evaluate BLI on a y-doubled grid, then keep the physical half.
        grid = _axisymmetric_grid(kgrid) if self.axisymmetric else kgrid
        points = trim_cart_points(grid, points)
        mask, flat_idx, values = _off_grid_bli(grid, points, scale, self.bli_tolerance, self.bli_type, self.single_precision, mask_only)
        if self.axisymmetric:
            mask, flat_idx, values = _crop_to_axisymmetric_half(kgrid, mask, flat_idx, values)
        return mask, flat_idx, values

    def get_distributed_source_signal(self, kgrid, source_signal, *, order=_DEFAULT_ORDER):
        """Distribute per-element source signals onto grid source points.

        Args:
            order: ``"C"`` for C-order (new API) or ``"F"`` for Fortran-order
                (legacy).  Default ``"F"`` — will change to ``"C"`` in a
                future release.
        """
        if order is _DEFAULT_ORDER:
            import warnings

            warnings.warn(
                "get_distributed_source_signal default order='F' will change to order='C' in a future release. "
                "Pass order='C' explicitly.",
                FutureWarning,
                stacklevel=2,
            )
            order = "F"

        start_time = time.time()
        self.check_for_elements()

        mask = np.zeros(grid_shape(kgrid), dtype=bool)
        element_bli = []
        for element_num in range(self.number_elements):
            element_mask, flat_idx, values = self._element_bli(kgrid, element_num)
            mask |= element_mask
            element_bli.append((flat_idx, values))
        mask_ind = np.where(mask.ravel(order=order) != 0)[0]
        num_source_points = int(np.sum(mask))

        Nt = np.shape(source_signal)[1]

        if self.single_precision:
            data_type = "float32"
            sz_bytes = num_source_points * Nt * 4
        else:
            data_type = "float64"
            sz_bytes = num_source_points * Nt * 8

        sz_ind = 1
        while sz_bytes > 1024:
            sz_bytes = sz_bytes / 1024
            sz_ind += 1

        prefixes = ["", "K", "M", "G", "T"]
        sz_bytes = np.round(sz_bytes, 2)  # TODO: should round to significant to map matlab functionality
        logging.log(
            logging.INFO,
            f"approximate size of source matrix: {str(sz_bytes)} {prefixes[sz_ind]} B ( {data_type} precision)",
        )

        source_signal = source_signal.astype(data_type)[: self.number_elements]

        # W[i, e] is the BLI weight of element e at mask point i, so W @ signals spreads each element onto the grid.
        distributed_source_signal = self._weight_matrix(element_bli, mask, mask_ind, order) @ source_signal

        end_time = time.time()
        logging.log(logging.INFO, f"total computation time : {end_time - start_time:.2f} s")

        return distributed_source_signal

    def combine_sensor_data(self, kgrid, sensor_data, *, order=_DEFAULT_ORDER):
        """Combine sensor data from grid points back to array elements.

        Args:
            order: ``"C"`` for C-order (new API) or ``"F"`` for Fortran-order
                (legacy).  Default ``"F"`` — will change to ``"C"`` in a
                future release.
        """
        if order is _DEFAULT_ORDER:
            import warnings

            warnings.warn(
                "combine_sensor_data default order='F' will change to order='C' in a future release. " "Pass order='C' explicitly.",
                FutureWarning,
                stacklevel=2,
            )
            order = "F"

        self.check_for_elements()

        mask = np.zeros(grid_shape(kgrid), dtype=bool)
        element_bli = []
        for element_num in range(self.number_elements):
            element_mask, flat_idx, values = self._element_bli(kgrid, element_num)
            mask |= element_mask
            element_bli.append((flat_idx, values))
        mask_ind = np.where(mask.ravel(order=order) != 0)[0]

        # Same W as the source path: W.T @ sensor_data gathers each element's weighted sensor samples.
        combined_sensor_data = self._weight_matrix(element_bli, mask, mask_ind, order).T @ sensor_data

        # Convert the weighted sum back to a spatial average over the element.
        for element_num in range(self.number_elements):
            m_grid = self.elements[element_num].measure / (kgrid.dx) ** (self.elements[element_num].dim)
            combined_sensor_data[element_num, :] /= m_grid

        return combined_sensor_data

    def _weight_matrix(self, element_bli, mask, mask_ind, order):
        """Sparse BLI weight matrix W.

        Rows are source/sensor mask points, in the same order as ``mask_ind``.
        Columns are array elements. ``W[i, e]`` is the BLI weight of element e
        at mask point i. Distributing a source is ``W @ element_signals``;
        combining sensor data is ``W.T @ sensor_data``.
        """
        rows, cols, data = [], [], []
        for element_num, (flat_f, values) in enumerate(element_bli):
            flat = reorder_flat_index(flat_f, mask.shape, order)
            nz = values != 0  # drop zero weights
            # mask_ind is sorted, so searchsorted gives each grid point's row in W
            rows.append(np.searchsorted(mask_ind, flat[nz]))
            cols.append(np.full(int(nz.sum()), element_num, dtype=int))  # column = element number
            data.append(values[nz])
        if not data or sum(len(v) for v in data) == 0:
            return csr_matrix((len(mask_ind), len(element_bli)))
        # assemble the CSR matrix from the COUP triples
        return csr_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(mask_ind), len(element_bli)),
        )

    def set_array_position(self, translation, rotation):
        """Set the array position using translation and rotation.

        Args:
            translation: Vector of translation values [dx, dy] or [dx, dy, dz]
            rotation: Single angle (in degrees) for 2D or [x_angle, y_angle, z_angle] for 3D
        """
        self.array_transformation = make_affine(translation, rotation)

    def set_affine_transform(self, affine_transform):
        # check array has elements
        if self.number_elements == 0:
            raise ValueError("Array must have at least one element before a transformation can be defined.")

        # check the input is the correct size
        sx, sy = affine_transform.shape
        if (self.dim == 2 and (sx != 3 or sy != 3)) or (self.dim == 3 and (sx != 4 or sy != 4)):
            raise ValueError("Affine transform must be a 3x3 matrix for arrays in 2D, and 4x4 for arrays in 3D.")

            # assign the transform
        self.array_transformation = affine_transform

    def get_element_positions(self):
        # initialise output
        element_pos = np.zeros((self.dim, self.number_elements))

        # loop through the elements and assign transformed position
        for i, element in enumerate(self.elements):
            element_pos[:, i] = self.affine(element.position)

        return element_pos


def _axisymmetric_grid(kgrid):
    """Return a y-doubled grid so the axis at y = 0 sits mid-grid.

    The axisymmetric field is the radial half-plane. Doubling y matches MATLAB
    kWaveArray: BLI near the axis is evaluated on a symmetric neighbourhood.
    """
    return kWaveGrid(Vector([kgrid.Nx, 2 * kgrid.Ny]), Vector([kgrid.dx, kgrid.dy]))


def _crop_to_axisymmetric_half(kgrid, mask, flat_idx, values):
    """Keep the y >= 0 half of the mirrored BLI and remap indices onto the Nx by Ny grid.

    MATLAB kWaveArray keeps ``grid_weights(:, Ny+1:end)`` after the same expansion.
    """
    nx = int(kgrid.Nx)
    y_idx = flat_idx // nx
    keep = y_idx >= kgrid.Ny
    flat_idx = flat_idx[keep] % nx + nx * (y_idx[keep] - kgrid.Ny)
    if values.size:
        values = values[keep]
    return mask[:, kgrid.Ny :], flat_idx, values


def off_grid_points(
    kgrid,
    points,
    scale=1,
    bli_tolerance=0.1,
    bli_type="sinc",
    mask_only=False,
    single_precision=False,
    debug=False,
    display_wait_bar=False,
):
    if not isinstance(mask_only, bool):
        raise ValueError("Optional input 'mask_only' must be Boolean.")
    if points.shape[0] != kgrid.dim:
        raise ValueError("Input points must be given as matrix with dimensions num_dims x num_points.")
    if np.isscalar(scale):
        scale = np.full(points.shape[1], scale)
    else:
        scale = np.asarray(scale).reshape(-1)
        if scale.size != points.shape[1]:
            raise ValueError("Input scale must be scalar or the same length as points.")
    if not isinstance(debug, bool):
        raise ValueError("Optional input 'Debug' must be Boolean.")
    if not (isinstance(bli_tolerance, (int, float)) and 0 < bli_tolerance < 1):
        raise ValueError("bli_tolerance should be a real scalar value between 0 and 1.")
    if bli_type not in ["sinc", "exact"]:
        raise ValueError("Optional input 'bli_type' must be either 'sinc' or 'exact'.")
    if not isinstance(single_precision, bool):
        raise ValueError("Optional input 'single_precision' must be Boolean.")
    if not isinstance(display_wait_bar, bool):
        raise ValueError("Optional input 'display_wait_bar' must be Boolean.")

    if display_wait_bar:
        import tqdm

        tqdm.tqdm(total=100, desc="Computing off-grid source mask...")

    mask, flat_idx, values = _off_grid_bli(kgrid, points, scale, bli_tolerance, bli_type, single_precision, mask_only)
    if mask_only:
        return mask
    weights = np.zeros(mask.size, dtype=values.dtype)
    weights[flat_idx] = values
    return weights.reshape(mask.shape, order="F")


def _off_grid_bli(kgrid, points, scale, bli_tolerance, bli_type, single_precision, mask_only=False):
    """Band-limited interpolation weights as a mask plus sparse Fortran-order samples.

    ``bli_type="exact"`` uses the full-grid periodic kernel. The default sinc
    path uses the tolerance-limited star stencil.
    """
    if bli_type == "exact":
        return _exact_bli(kgrid, points, scale, single_precision, mask_only)
    return _star_stencil_bli(kgrid, points, scale, bli_tolerance, single_precision, mask_only)


def _bli_arrays(kgrid, points, scale, single_precision):
    """Return points, one scale per point, the weight dtype, and the field shape."""
    dtype = np.float32 if single_precision else np.float64
    points = np.asarray(points, dtype=float)
    n_points = points.shape[1]
    scale = np.full(n_points, scale, dtype=float) if np.isscalar(scale) else np.asarray(scale, dtype=float).reshape(-1)
    return points, scale, dtype, grid_shape(kgrid)


def _separable_bli_field(bli, shape):
    """Outer product of 1D BLI kernels, in k-Wave's 1D, 2D, or 3D field layout."""
    if len(bli) == 1:
        return bli[0]
    if len(bli) == 2:
        return bli[0] @ bli[1].T
    return np.reshape(np.kron(bli[1] @ bli[2].T, bli[0]), shape)


def _star_offsets(dim, bli_tolerance):
    """Star-stencil index offsets whose absolute product is at most ceil(1 / (pi * tolerance))."""
    decay = int(np.ceil(1 / (np.pi * bli_tolerance)))
    axis = np.arange(-decay, decay + 1)
    mesh = np.meshgrid(*([axis] * dim), indexing="ij")
    keep = np.abs(np.prod(np.stack(mesh), axis=0)) <= decay
    return [m[keep] for m in mesh]


def _star_stencil_chunk(points, scale, coords, sizes, spacings, offsets, dx, mask_only):
    """Star-stencil voxels and truncated-sinc weights for one chunk of source points."""
    ongrid_threshold = dx * 1e-3  # on-grid test uses dx in every direction
    nearest = [nearest_grid_index(coords[d], points[d]) for d in range(points.shape[0])]
    on_grid = [np.abs(coords[d][nearest[d]] - points[d]) < ongrid_threshold for d in range(points.shape[0])]
    index, valid = [], None
    bli = None if mask_only else np.ones((points.shape[1], offsets[0].size))
    for d in range(points.shape[0]):
        idx = nearest[d][:, None] + offsets[d][None, :]
        inside = (idx >= 0) & (idx < sizes[d])
        inside &= (~on_grid[d][:, None]) | (offsets[d][None, :] == 0)  # collapse axes that sit on a grid line
        valid = inside if valid is None else (valid & inside)
        idx = np.clip(idx, 0, sizes[d] - 1)
        if not mask_only:
            # Distance from this source point to each stencil neighbour, then the 1D sinc.
            bli *= sinc(np.pi / spacings[d] * (coords[d][idx] - points[d, :, None]))
        index.append(idx)
    flat = fortran_flat_index(index, sizes)
    occupied = flat[valid]
    if mask_only:
        return occupied, np.array([]), occupied
    return occupied, (scale[:, None] * bli)[valid], occupied


def _sum_sparse_weights(flat_acc, val_acc, chunk_flat, chunk_val, dtype):
    """Add a chunk of sparse weights, summing values that land on the same voxel."""
    flat, inv = np.unique(np.concatenate([flat_acc, chunk_flat]), return_inverse=True)
    values = np.bincount(inv, weights=np.concatenate([val_acc, chunk_val])).astype(dtype)
    return flat, values


def _exact_bli(kgrid, points, scale, single_precision, mask_only=False):
    """Exact band-limited interpolant of each off-grid point on the whole grid.

    A band-limited point source is the product of 1D periodic delta kernels
    (the periodic sinc). This path evaluates that product at every grid point
    and sums the scaled fields. It returns an all-true mask when any point is
    present, Fortran-order flat indices for the whole grid, and the summed
    weights. Used when ``bli_type="exact"``, because the star stencil is only
    an approximation of this kernel.
    """
    points, scale, dtype, shape = _bli_arrays(kgrid, points, scale, single_precision)
    n_points = points.shape[1]
    mask = np.full(shape, n_points > 0, dtype=bool)
    if mask_only or n_points == 0:
        return mask, np.array([], dtype=int), np.array([], dtype=dtype)

    coords = [c.reshape(-1, 1) for c in grid_coords(kgrid)]
    sizes = [int(n) for n in kgrid.N]
    spacings = [kgrid.dx, kgrid.dy, kgrid.dz][: kgrid.dim]
    weights = np.zeros(shape, dtype=dtype)
    for point_ind in range(n_points):
        kernels = [get_delta_bli(sizes[d], spacings[d], coords[d], points[d, point_ind]) for d in range(kgrid.dim)]
        weights += scale[point_ind] * _separable_bli_field(kernels, shape)
    return mask, np.arange(mask.size), weights.ravel(order="F")


def _star_stencil_bli(kgrid, points, scale, bli_tolerance, single_precision, mask_only=False):
    """Truncated-sinc band-limited interpolant on the k-Wave star stencil.

    The interpolant is the product of 1D sinc functions centred on each source
    point. Only stencil neighbours are evaluated: index offsets whose absolute
    product is at most ``ceil(1 / (pi * bli_tolerance))``. Samples that land on
    a grid line drop the off-line neighbours, where the sinc is zero. The
    function returns the occupancy mask, Fortran-order flat indices of the
    occupied voxels, and the summed weights. Used for the default
    ``bli_type="sinc"`` path.
    """
    points, scale, dtype, shape = _bli_arrays(kgrid, points, scale, single_precision)
    offsets = _star_offsets(kgrid.dim, bli_tolerance)
    coords = grid_coords(kgrid)
    sizes = [int(n) for n in kgrid.N]
    spacings = [kgrid.dx, kgrid.dy, kgrid.dz][: kgrid.dim]

    flat_acc = np.zeros(0, dtype=int)
    val_acc = np.zeros(0, dtype=dtype)
    occ_acc = np.zeros(0, dtype=int)
    for start in range(0, points.shape[1], 1024):
        stop = min(start + 1024, points.shape[1])
        chunk_flat, chunk_val, occupied = _star_stencil_chunk(
            points[:, start:stop], scale[start:stop], coords, sizes, spacings, offsets, kgrid.dx, mask_only
        )
        occ_acc = np.unique(np.concatenate([occ_acc, occupied]))
        if not mask_only:
            flat_acc, val_acc = _sum_sparse_weights(flat_acc, val_acc, chunk_flat, chunk_val, dtype)

    mask = np.zeros(int(np.prod(shape)), dtype=bool)
    mask[occ_acc] = True
    mask = mask.reshape(shape, order="F")
    if mask_only:
        return mask, occ_acc, val_acc
    return mask, flat_acc, val_acc
