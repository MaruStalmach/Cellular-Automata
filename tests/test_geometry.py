import numpy as np
import pytest

from cellular_automata.Geometry import Geometry

init_test_data = [
    ((10, 10), "xy", "y", 2, 100, {1}, 8),
    ((3, 4, 2), "xyz", "xy", 3, 24, {0, 1}, 26),
    ((5,), "x", "", 1, 5, set(), 2),
    ((2, 2, 2, 2), "xyza", "xyza", 4, 16, {0, 1, 2, 3}, 80),
]


@pytest.mark.parametrize(
    "size, axes, periodicity, expected_ndim, expected_num_cells, expected_periodic_dims, expected_offsets",
    init_test_data,
)
def test_geometry_initialization(
    size,
    axes,
    periodicity,
    expected_ndim,
    expected_num_cells,
    expected_periodic_dims,
    expected_offsets,
):
    geometry = Geometry(size=size, axes=axes, periodicity=periodicity)

    assert geometry.ndim == expected_ndim
    assert geometry.num_cells == expected_num_cells
    assert geometry.periodic_dims == expected_periodic_dims
    assert len(geometry._offsets) == expected_offsets
    assert geometry._offsets.dtype == np.int64


@pytest.mark.parametrize("periodicity", ["true", "xw", "a"])
def test_unknown_periodicity_letters_are_rejected(periodicity):
    # "true" used to give a closed box without complaint
    with pytest.raises(ValueError, match="periodicity .* not in axes 'xyz'"):
        Geometry((3, 3, 3), axes="xyz", periodicity=periodicity)


@pytest.mark.parametrize("periodicity", ["", "z", "XY", "xyz"])
def test_periodicity_letters_from_the_axes_are_accepted(periodicity):
    geometry = Geometry((3, 3, 3), axes="xyz", periodicity=periodicity)

    assert len(geometry.periodic_dims) == len(periodicity)


@pytest.mark.parametrize("size, axes", [((3, 3, 3), "xy"), ((3, 3), "xyz")])
def test_axes_need_one_letter_per_dimension(size, axes):
    with pytest.raises(ValueError, match="one letter per dimension"):
        Geometry(size, axes=axes, periodicity="")


def test_periodicity_must_name_an_axis_of_the_grid():
    # "z" is a known letter but a 2D grid has no z axis
    with pytest.raises(ValueError, match="periodicity 'z' has letters 'z' not in axes 'xy'"):
        Geometry((3, 3), axes="xy", periodicity="z")
