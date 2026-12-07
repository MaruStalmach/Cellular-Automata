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
