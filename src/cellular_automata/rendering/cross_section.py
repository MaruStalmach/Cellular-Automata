"""Cross-section selection for the renderer (numpy only, no OpenGL)."""

import numpy as np


def cross_section_view(
    state: np.ndarray, axis: int, layer: int
) -> tuple[np.ndarray, list[int], int]:
    """One layer of `state` cut across spatial `axis` (0-2).

    `state` holds the grid in its last three axes; when several keys are rendered they
    are stacked on a leading axis, which is kept. `layer` is clamped to the axis.

    Returns (visible cells, grid shape with `axis` set to 1, clamped layer).
    """
    grid_shape = list(state.shape[-3:])
    layer = int(np.clip(layer, 0, grid_shape[axis] - 1))
    sel: list[slice | int] = [slice(None)] * state.ndim
    sel[state.ndim - 3 + axis] = layer
    grid_shape[axis] = 1
    return state[tuple(sel)], grid_shape, layer
