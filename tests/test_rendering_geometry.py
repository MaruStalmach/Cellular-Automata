"""Renderer helpers that need no OpenGL: mesh data and the cross-section slice (HYG-7)."""

import hashlib

import numpy as np
import pytest

from cellular_automata.rendering.cross_section import cross_section_view
from cellular_automata.rendering.geometry_data import CUBE_VERTICES, QUAD_VERTICES


def test_cube_vertices_are_36_xyz_corners_of_a_unit_cube():
    assert CUBE_VERTICES.dtype == np.float32
    assert CUBE_VERTICES.shape == (6 * 2 * 3 * 3,)  # flat: faces x triangles x vertices x xyz
    assert set(np.abs(CUBE_VERTICES).tolist()) == {0.5}


def test_quad_vertices_are_six_xyz_uv_vertices():
    assert QUAD_VERTICES.dtype == np.float32
    assert QUAD_VERTICES.shape == (2 * 3 * 5,)  # flat: triangles x vertices x (x, y, z, u, v)
    quad = QUAD_VERTICES.reshape(6, 5)
    assert set(np.abs(quad[:, :2]).ravel().tolist()) == {1.0}
    assert (quad[:, 2] == 0).all()
    np.testing.assert_array_equal(quad[:, 3:], (quad[:, :2] + 1) / 2)


def test_mesh_data_is_unchanged_from_the_inline_arrays():
    """Byte-for-byte the arrays that used to be built inside CARenderer.__init__."""
    assert hashlib.sha256(CUBE_VERTICES.tobytes()).hexdigest() == (
        "2835aa17f2ad50b6d91030d1d8fa1cbb11d46a241bfae4769059b2226f993a69"
    )
    assert hashlib.sha256(QUAD_VERTICES.tobytes()).hexdigest() == (
        "c87d9e2ce6f0a95f7d97720874a8cb1325717a00399b24baf0c72b37134a99bb"
    )


GRID = np.arange(4 * 5 * 6).reshape(4, 5, 6)


@pytest.mark.parametrize(
    "axis, grid_shape, cut",
    [(0, [1, 5, 6], (5, 6)), (1, [4, 1, 6], (4, 6)), (2, [4, 5, 1], (4, 5))],
)
@pytest.mark.parametrize("layer", [0, 2, 3])
def test_cross_section_cuts_one_layer_along_each_axis(axis, grid_shape, cut, layer):
    visible, shape, used = cross_section_view(GRID, axis, layer)

    np.testing.assert_array_equal(visible, np.take(GRID, layer, axis=axis))
    assert visible.shape == cut
    assert shape == grid_shape
    assert used == layer


@pytest.mark.parametrize("axis, layer, clamped", [(0, 9, 3), (1, 9, 4), (2, 9, 5), (1, -2, 0)])
def test_cross_section_clamps_the_layer_to_the_cut_axis(axis, layer, clamped):
    visible, _, used = cross_section_view(GRID, axis, layer)

    assert used == clamped and type(used) is int
    np.testing.assert_array_equal(visible, np.take(GRID, clamped, axis=axis))


def test_cross_section_keeps_a_leading_key_axis():
    keys = np.stack([GRID, -GRID])

    visible, shape, _ = cross_section_view(keys, 1, 2)

    assert visible.shape == (2, 4, 6)
    np.testing.assert_array_equal(visible[1], -GRID[:, 2, :])
    assert shape == [4, 1, 6]


def test_cross_section_does_not_modify_the_state():
    state = GRID.copy()

    cross_section_view(state, 0, 1)

    np.testing.assert_array_equal(state, GRID)
