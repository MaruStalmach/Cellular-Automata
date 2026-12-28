from itertools import product

import numpy as np
import pytest

from cellular_automata.config.Parser import build_simulation
from cellular_automata.Geometry import Geometry
from cellular_automata.neighbourhoods.MooreNeighbourhood import MooreNeighbourhood
from cellular_automata.neighbourhoods.VonNeumannNeighbourhood import VonNeumannNeighbourhood


@pytest.fixture
def moore():
    return MooreNeighbourhood()


@pytest.fixture
def von_neumann():
    return VonNeumannNeighbourhood()


###### 1D


def test_moore_1d(moore: MooreNeighbourhood):
    """should shift the index one forward and one back for 1D"""
    offsets = moore.generate_offsets(ndim=1, radius=1)
    expected = np.array([[-1], [1]], dtype=np.int64)

    offsets = offsets[np.lexsort(offsets.T)]
    expected = expected[np.lexsort(expected.T)]

    assert np.array_equal(offsets, expected)


def test_von_neumann_1d(von_neumann: VonNeumannNeighbourhood):
    """should shift the index one forward and one back for 1D"""
    offsets = von_neumann.generate_offsets(ndim=1, radius=1)
    expected = np.array([[-1], [1]], dtype=np.int64)

    offsets = offsets[np.lexsort(offsets.T)]
    expected = expected[np.lexsort(expected.T)]

    np.testing.assert_array_equal(offsets, expected)


###### 2D


def test_moore_2d(moore: MooreNeighbourhood):
    """should shift the index one forward and one back +
    one above and one below + diagonals for 2D"""
    offsets = moore.generate_offsets(ndim=2, radius=1)

    assert len(offsets) == 8

    # center should not be in offsets
    for offset in offsets:
        assert not (offset[0] == 0 and offset[1] == 0)

    expected = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]]
    for point in expected:
        assert any(np.array_equal(offset, point) for offset in offsets)


def test_von_neumann_2d(von_neumann: VonNeumannNeighbourhood):
    """should shift the index one forward and one back +
    one above and one below for 2D"""
    offsets = von_neumann.generate_offsets(ndim=2, radius=1)
    expected = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)

    assert len(offsets) == 4

    offsets = offsets[np.lexsort(offsets.T)]
    expected = expected[np.lexsort(expected.T)]

    assert np.array_equal(offsets, expected)


@pytest.mark.parametrize("ndim, radius", [(0, 1), (2, 0)])
def test_invalid_arguments(
    moore: MooreNeighbourhood,
    von_neumann: VonNeumannNeighbourhood,
    ndim: int,
    radius: int,
):

    with pytest.raises(ValueError):
        moore.generate_offsets(ndim=ndim, radius=radius)

    with pytest.raises(ValueError):
        von_neumann.generate_offsets(ndim=ndim, radius=radius)


###### 3D


def test_moore_3d(moore):
    """should shift the index one forward and one back +
    one above and one below in each dim + diagonals for 3D"""
    offsets = moore.generate_offsets(ndim=3, radius=1)

    assert len(offsets) == 26

    for offset in offsets:
        assert not all(component == 0 for component in offset)

    expected_set = set(product((-1, 0, 1), repeat=3))
    expected_set.remove((0, 0, 0))

    actual_set = set(tuple(offset) for offset in offsets)
    assert actual_set == expected_set


def test_von_neumann_3d(von_neumann):
    """should shift the index one forward and one back +
    one above and one below in each dim for 3D"""
    offsets = von_neumann.generate_offsets(ndim=3, radius=1)

    assert len(offsets) == 6

    expected_set = {(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)}

    actual_set = set(tuple(offset) for offset in offsets)
    assert actual_set == expected_set


def test_radius_fills_every_cell_within_it_3d(moore, von_neumann):
    """D9 (#89): radius r means every cell within r, not only cells at exactly +-r."""
    radius = 2
    moore_offsets = {tuple(o) for o in moore.generate_offsets(ndim=3, radius=radius)}
    vn_offsets = {tuple(o) for o in von_neumann.generate_offsets(ndim=3, radius=radius)}

    cube = set(product(range(-2, 3), repeat=3)) - {(0, 0, 0)}
    assert moore_offsets == cube  # Chebyshev distance <= 2: 5**3 - 1 = 124
    assert vn_offsets == {o for o in cube if sum(map(abs, o)) <= 2}  # Manhattan: 24
    assert len(moore_offsets) == 124 and len(vn_offsets) == 24
    assert (-1, 0, 0) in vn_offsets and (1, 1, 0) in vn_offsets and (2, 0, 0) in vn_offsets


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_radius_one_keeps_the_old_offset_order(moore, von_neumann, ndim):
    """Rules pick neighbours by index, so radius 1 must not reorder the offsets."""
    np.testing.assert_array_equal(
        moore.generate_offsets(ndim=ndim, radius=1),
        [o for o in product((-1, 0, 1), repeat=ndim) if any(o)],
    )
    np.testing.assert_array_equal(
        von_neumann.generate_offsets(ndim=ndim, radius=1),
        [
            [(sign if axis == dim else 0) for axis in range(ndim)]
            for dim in range(ndim)
            for sign in (-1, 1)
        ],
    )


def test_von_neumann_lists_offsets_by_distance(von_neumann):
    distances = [sum(map(abs, o)) for o in von_neumann.generate_offsets(ndim=2, radius=3)]

    assert distances == sorted(distances)
    assert len(distances) == 24  # 4 + 8 + 12


def test_geometry_and_config_pass_the_radius():
    assert len(Geometry((5, 5, 5), axes="xyz", periodicity="", radius=2)._offsets) == 124
    assert Geometry((5, 5, 5), axes="xyz", periodicity="").radius == 1
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="radius"):
            Geometry((5, 5, 5), axes="xyz", periodicity="", radius=bad)

    config = {
        "sim": {"size": [5, 5, 5], "periodicity": "", "max_steps": 1, "seed": 1, "radius": 2},
        "state_keys": [{"name": "alive"}],
        "rules": [{"name": "GameOfLife3D", "args": {"time_step": 1}}],
    }
    assert build_simulation(config).geometry.radius == 2
