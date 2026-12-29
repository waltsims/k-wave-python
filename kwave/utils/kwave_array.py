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
        integration_points, scale = self._element_points_and_scale(kgrid, element_num)
        if mask_only:
            return self._element_bli_fields(kgrid, integration_points, scale, mask_only=True)[0]
        return self._element_bli_fields(kgrid, integration_points, scale)[1]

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

    def _element_bli_fields(self, kgrid, integration_points, scale, mask_only=False):
        """Band-limited mask and weights for one element's integration points."""
        if self.axisymmetric:
            # Mirror the grid in y so sources near y = 0 still see a symmetric neighbourhood.
            kgrid_expanded = kWaveGrid(Vector([kgrid.Nx, 2 * kgrid.Ny]), Vector([kgrid.dx, kgrid.dy]))
            integration_points = trim_cart_points(kgrid_expanded, integration_points)
            mask, grid_weights = _off_grid_mask_and_weights(
                kgrid_expanded,
                integration_points,
                scale,
                bli_tolerance=self.bli_tolerance,
                bli_type=self.bli_type,
                single_precision=self.single_precision,
                mask_only=mask_only,
            )
            weights = None if grid_weights is None else grid_weights[:, kgrid.Ny :]
            return mask[:, kgrid.Ny :], weights

        integration_points = trim_cart_points(kgrid, integration_points)
        return _off_grid_mask_and_weights(
            kgrid,
            integration_points,
            scale,
            bli_tolerance=self.bli_tolerance,
            bli_type=self.bli_type,
            single_precision=self.single_precision,
            mask_only=mask_only,
        )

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

        mask, element_coo = self._array_mask_and_coo(kgrid)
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

        # One BLI evaluation per element supplies both the mask and the weights.
        weight_matrix = self._weight_matrix_from_coo(element_coo, mask, mask_ind, order)
        distributed_source_signal = weight_matrix @ source_signal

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

        mask, element_coo = self._array_mask_and_coo(kgrid)
        mask_ind = np.where(mask.ravel(order=order) != 0)[0]

        weight_matrix = self._weight_matrix_from_coo(element_coo, mask, mask_ind, order)
        combined_sensor_data = weight_matrix.T @ sensor_data

        # Convert the weighted sum back to a spatial average over the element.
        for element_num in range(self.number_elements):
            m_grid = self.elements[element_num].measure / (kgrid.dx) ** (self.elements[element_num].dim)
            combined_sensor_data[element_num, :] /= m_grid

        return combined_sensor_data

    def _array_mask_and_coo(self, kgrid):
        """Binary array mask and per-element sparse BLI weights from one pass each."""
        mask = np.squeeze(np.zeros((kgrid.Nx, kgrid.Ny, max(kgrid.Nz, 1)), dtype=bool))
        element_coo = []
        for element_num in range(self.number_elements):
            element_mask, flat_idx, values = self._element_bli_coo(kgrid, element_num)
            mask = np.bitwise_or(np.squeeze(mask), element_mask)
            element_coo.append((flat_idx, values))
        return mask, element_coo

    def _element_bli_coo(self, kgrid, element_num):
        """Sparse F-order weights for one element, plus its binary mask."""
        integration_points, scale = self._element_points_and_scale(kgrid, element_num)
        if self.axisymmetric:
            kgrid_expanded = kWaveGrid(Vector([kgrid.Nx, 2 * kgrid.Ny]), Vector([kgrid.dx, kgrid.dy]))
            integration_points = trim_cart_points(kgrid_expanded, integration_points)
            mask, flat_idx, values = _off_grid_coo(
                kgrid_expanded,
                integration_points,
                scale,
                bli_tolerance=self.bli_tolerance,
                bli_type=self.bli_type,
                single_precision=self.single_precision,
            )
            return _crop_axisymmetric_coo(mask, flat_idx, values, kgrid)

        integration_points = trim_cart_points(kgrid, integration_points)
        return _off_grid_coo(
            kgrid,
            integration_points,
            scale,
            bli_tolerance=self.bli_tolerance,
            bli_type=self.bli_type,
            single_precision=self.single_precision,
        )

    def _weight_matrix_from_coo(self, element_coo, mask, mask_ind, order):
        """Sparse map from element signals to flattened mask points.

        Rows follow ``mask_ind`` (the array mask raveled in ``order``). Columns
        are elements.
        """
        n_mask = len(mask_ind)
        n_elements = len(element_coo)
        rows, cols, data = [], [], []
        shape = mask.shape
        for element_num, (flat_f, values) in enumerate(element_coo):
            if order == "F":
                flat = flat_f
            else:
                flat = np.ravel_multi_index(np.unravel_index(flat_f, shape, order="F"), shape, order=order)
            nz = values != 0
            rows.append(np.searchsorted(mask_ind, flat[nz]))
            cols.append(np.full(int(nz.sum()), element_num, dtype=int))
            data.append(values[nz])
        if not data or sum(len(v) for v in data) == 0:
            return csr_matrix((n_mask, n_elements))
        return csr_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_mask, n_elements),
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
    mask, weights = _off_grid_mask_and_weights(
        kgrid,
        points,
        scale,
        bli_tolerance=bli_tolerance,
        bli_type=bli_type,
        single_precision=single_precision,
        debug=debug,
        display_wait_bar=display_wait_bar,
        mask_only=mask_only,
    )
    return mask if mask_only else weights


def _off_grid_mask_and_weights(
    kgrid,
    points,
    scale=1,
    bli_tolerance=0.1,
    bli_type="sinc",
    single_precision=False,
    debug=False,
    display_wait_bar=False,
    mask_only=False,
):
    """Return the BLI occupancy mask and the accumulated interpolation weights."""
    # check dimensions of points input
    if points.shape[0] != kgrid.dim:
        raise ValueError("Input points must be given as matrix with dimensions num_dims x num_points.")

    # get the number of off-grid points
    num_points = points.shape[1]

    # expand scale value if scalar; accept lists and column vectors
    if np.isscalar(scale):
        scale = np.full(num_points, scale)
    else:
        scale = np.asarray(scale).reshape(-1)
        if scale.size != num_points:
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

    # reassign bli_tolerance if bli_type is 'exact'
    if bli_type == "exact":
        bli_tolerance = 0

    weight_type = np.float32 if single_precision else np.float64
    grid_shape = _grid_shape(kgrid)

    if display_wait_bar:
        import tqdm

        tqdm.tqdm(total=100, desc="Computing off-grid source mask...")

    if bli_tolerance == 0:
        # Full-grid BLI: every voxel is in the mask once any source point exists.
        mask = np.zeros(grid_shape, dtype=bool)
        if num_points:
            mask[...] = True
        if mask_only:
            return mask, None
        weights = _full_grid_bli(kgrid, points, scale, bli_type, np.zeros(grid_shape, dtype=weight_type))
        return mask, weights

    flat_idx, values, occupied = _star_bli_coo(kgrid, points, scale, bli_tolerance, weight_type, compute_weights=not mask_only)
    mask = np.zeros(int(np.prod(grid_shape)), dtype=bool)
    mask[occupied] = True
    mask = mask.reshape(grid_shape, order="F")
    if mask_only:
        return mask, None
    _, weights = _densify_bli(kgrid, flat_idx, values, occupied, weight_type)
    if display_wait_bar:
        tqdm.update(100)
    return mask, weights


def _off_grid_coo(kgrid, points, scale, bli_tolerance, bli_type, single_precision):
    """Sparse BLI weights: occupancy mask, F-order indices, and values."""
    if bli_type == "exact":
        mask, weights = _off_grid_mask_and_weights(
            kgrid, points, scale, bli_tolerance=bli_tolerance, bli_type=bli_type, single_precision=single_precision
        )
        flat_idx = np.flatnonzero(np.ravel(mask, order="F"))
        return mask, flat_idx, np.ravel(weights, order="F")[flat_idx]

    if np.isscalar(scale):
        scale = np.full(points.shape[1], scale)
    else:
        scale = np.asarray(scale).reshape(-1)
    dtype = np.float32 if single_precision else np.float64
    flat_idx, values, occupied = _star_bli_coo(kgrid, points, scale, bli_tolerance, dtype)
    shape = _grid_shape(kgrid)
    mask = np.zeros(int(np.prod(shape)), dtype=bool)
    mask[occupied] = True
    return mask.reshape(shape, order="F"), flat_idx, values


def _crop_axisymmetric_coo(mask, flat_idx, values, kgrid):
    """Keep the y >= 0 half of an expanded axisymmetric BLI."""
    nx = kgrid.Nx
    y_idx = flat_idx // nx
    keep = y_idx >= kgrid.Ny
    flat_crop = (flat_idx[keep] % nx) + nx * (y_idx[keep] - kgrid.Ny)
    return mask[:, kgrid.Ny :], flat_crop, values[keep]


def _densify_bli(kgrid, flat_idx, values, occupied, dtype):
    shape = _grid_shape(kgrid)
    weights = np.zeros(int(np.prod(shape)), dtype=dtype)
    mask = np.zeros(int(np.prod(shape)), dtype=bool)
    weights[flat_idx] = values
    mask[occupied] = True
    return mask.reshape(shape, order="F"), weights.reshape(shape, order="F")


def _sum_duplicate_indices(flat, values):
    if flat.size == 0:
        return flat, values
    order = np.argsort(flat, kind="mergesort")
    flat = flat[order]
    values = values[order]
    breaks = np.flatnonzero(np.concatenate(([True], flat[1:] != flat[:-1])))
    return flat[breaks], np.add.reduceat(values, breaks)


def _grid_shape(kgrid):
    if kgrid.dim == 1:
        return (kgrid.Nx, 1)
    if kgrid.dim == 2:
        return (kgrid.Nx, kgrid.Ny)
    return (kgrid.Nx, kgrid.Ny, kgrid.Nz)


def _full_grid_bli(kgrid, points, scale, bli_type, weights):
    """Sum a separable BLI over the whole grid for each source point."""
    x_vec = kgrid.x_vec
    pi_on_dx = np.pi / kgrid.dx
    nx = int(kgrid.Nx)
    if kgrid.dim > 1:
        y_vec = kgrid.y_vec
        pi_on_dy = np.pi / kgrid.dy
        ny = int(kgrid.Ny)
    if kgrid.dim > 2:
        z_vec = kgrid.z_vec
        pi_on_dz = np.pi / kgrid.dz
        nz = int(kgrid.Nz)

    for point_ind in range(points.shape[1]):
        point = points[:, point_ind]
        if kgrid.nonuniform:
            point, BLIscale = mapPoint(kgrid, point)  # noqa: F821

        if kgrid.dim == 1:
            if bli_type == "sinc":
                weights = weights + scale[point_ind] * sinc(pi_on_dx * (x_vec - point[0]))
            else:
                weights = weights + scale[point_ind] * get_delta_bli(nx, kgrid.dx, x_vec, point[0])
        elif kgrid.dim == 2:
            if bli_type == "sinc":
                bli_x = sinc(pi_on_dx * (x_vec - point[0]))
                bli_y = sinc(pi_on_dy * (y_vec - point[1]))
            else:
                bli_x = get_delta_bli(nx, kgrid.dx, x_vec, point[0])
                bli_y = get_delta_bli(ny, kgrid.dy, y_vec, point[1])
            weights = weights + scale[point_ind] * (bli_x @ bli_y.T)
        else:
            if bli_type == "sinc":
                bli_x = sinc(pi_on_dx * (x_vec - point[0]))
                bli_y = sinc(pi_on_dy * (y_vec - point[1]))
                bli_z = sinc(pi_on_dz * (z_vec - point[2]))
            else:
                bli_x = get_delta_bli(nx, kgrid.dx, x_vec, point[0])
                bli_y = get_delta_bli(ny, kgrid.dy, y_vec, point[1])
                bli_z = get_delta_bli(nz, kgrid.dz, z_vec, point[2])
            weights = weights + scale[point_ind] * np.reshape(
                np.kron(bli_y @ bli_z.T, bli_x),
                [kgrid.Nx, kgrid.Ny, kgrid.Nz],
            )
    return weights


def _star_offsets(dim, bli_tolerance):
    """Integer offsets of the band-limited interpolation star.

    Neighbours with |i j| (2D) or |i j k| (3D) above ceil(1 / (pi * tolerance))
    are dropped, matching the truncated sinc support used by k-Wave.
    """
    decay = int(np.ceil(1 / (np.pi * bli_tolerance)))
    axis = np.arange(-decay, decay + 1)
    if dim == 1:
        return (axis,)
    if dim == 2:
        ii, jj = np.meshgrid(axis, axis, indexing="ij")
        keep = np.abs(ii * jj) <= decay
        return ii[keep], jj[keep]
    ii, jj, kk = np.meshgrid(axis, axis, axis, indexing="ij")
    keep = np.abs(ii * jj * kk) <= decay
    return ii[keep], jj[keep], kk[keep]


def _nearest_grid_index(grid_vec, coords):
    """Index of the nearest grid coordinate; ties keep the lower index."""
    grid_vec = np.asarray(grid_vec).ravel()
    return np.abs(grid_vec[None, :] - np.asarray(coords)[:, None]).argmin(axis=1)


def _star_bli_coo(kgrid, points, scale, bli_tolerance, dtype, compute_weights=True):
    """Sparse truncated-sinc weights for every integration point.

    For each point the BLI is the product of 1D sincs along each axis. Samples
    that land on a grid line drop the off-line neighbours, whose sinc is zero.
    Contributions that share a voxel are summed after each chunk, so memory
    stays proportional to the chunk and the occupied voxels.
    """
    dim = kgrid.dim
    offsets = _star_offsets(dim, bli_tolerance)
    grid_vecs = [np.asarray(kgrid.x_vec).ravel()]
    spacings = [kgrid.dx]
    sizes = [kgrid.Nx]
    if dim > 1:
        grid_vecs.append(np.asarray(kgrid.y_vec).ravel())
        spacings.append(kgrid.dy)
        sizes.append(kgrid.Ny)
    if dim > 2:
        grid_vecs.append(np.asarray(kgrid.z_vec).ravel())
        spacings.append(kgrid.dz)
        sizes.append(kgrid.Nz)

    # On-grid test uses dx in every direction, matching the original k-Wave rule.
    ongrid_threshold = kgrid.dx * 1e-3
    scale = np.asarray(scale).reshape(-1)
    chunk = 1024
    n_points = points.shape[1]
    flat_acc = np.zeros(0, dtype=int)
    val_acc = np.zeros(0, dtype=dtype)
    occ_acc = np.zeros(0, dtype=int)

    for start in range(0, n_points, chunk):
        stop = min(start + chunk, n_points)
        nearest = [_nearest_grid_index(grid_vecs[d], points[d, start:stop]) for d in range(dim)]
        on_grid = [np.abs(grid_vecs[d][nearest[d]] - points[d, start:stop]) < ongrid_threshold for d in range(dim)]
        index = []
        valid = None
        bli = np.ones((stop - start, offsets[0].size)) if compute_weights else None
        for d in range(dim):
            idx = nearest[d][:, None] + offsets[d][None, :]
            inside = (idx >= 0) & (idx < sizes[d])
            # Collapse the star on axes where the source sits on a grid line.
            inside &= (~on_grid[d][:, None]) | (offsets[d][None, :] == 0)
            valid = inside if valid is None else (valid & inside)
            idx_safe = np.clip(idx, 0, sizes[d] - 1)
            if compute_weights:
                delta = grid_vecs[d][idx_safe] - points[d, start:stop, None]
                bli *= sinc(np.pi / spacings[d] * delta)
            index.append(idx_safe)

        flat = index[0]
        stride = sizes[0]
        for d in range(1, dim):
            flat = flat + stride * index[d]
            stride *= sizes[d]

        chunk_flat = flat[valid]
        occ_acc = np.unique(np.concatenate([occ_acc, chunk_flat]))
        if compute_weights:
            chunk_val = (scale[start:stop, None] * bli)[valid]
            flat_acc, val_acc = _sum_duplicate_indices(
                np.concatenate([flat_acc, chunk_flat]),
                np.concatenate([val_acc, chunk_val]).astype(dtype, copy=False),
            )

    if not compute_weights:
        return occ_acc, val_acc, occ_acc
    return flat_acc, val_acc, occ_acc
