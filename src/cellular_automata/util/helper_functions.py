import numpy as np

from cellular_automata.Geometry import Geometry
from cellular_automata.registry import register_initialiser


@register_initialiser
def init_block(size, start, block_size, value):
    res = np.zeros(size, dtype=np.uint8)
    sel = [
        slice(start[0], start[0] + block_size[0]),
        slice(start[1], start[1] + block_size[1]),
        slice(start[2], start[2] + block_size[2]),
    ]
    res[tuple(sel)] = value
    return res


@register_initialiser
def random_seeds(size, n, value, rng: np.random.Generator | None = None, walls=None):
    """`n` cells at random positions on the wall set to `value` (repeats may coincide).

    The first three dimensions of `size` are x, y and z; any further one is a layer
    axis, and every layer of a chosen cell is set. `walls` are faces such as ["z-"]
    (the low-z face). Default: the config's `sim.walls` (the parser passes them), or
    ["z-"]. With several walls each seed lands on one of them at random.
    """
    if rng is None:
        rng = np.random.default_rng()
    size = tuple(size)
    if len(size) < 3:
        raise ValueError(f"random_seeds needs a 3D size (x, y, z[, layers]), got {size}")
    spatial = size[:3]
    walls = ["z-"] if walls is None else walls
    parsed = Geometry(size=spatial, axes="xyz", periodicity="").parse_walls(walls, "random_seeds")
    single = len(parsed) == 1
    coords = [
        np.zeros(n, dtype=np.int64)
        if single and axis == parsed[0][0]
        # with one wall its axis is never drawn, so the draws match the old z = 0 version
        else rng.integers(spatial[axis], size=(n,))
        for axis in range(3)
    ]
    which = np.zeros(n, dtype=np.int64) if single else rng.integers(len(parsed), size=(n,))
    for wall_index, (axis, side) in enumerate(parsed):
        on_this_wall = which == wall_index
        coords[axis][on_this_wall] = 0 if side < 0 else spatial[axis] - 1
    res = np.zeros(size, dtype=np.uint8)
    res[tuple(coords)] = value
    return res
