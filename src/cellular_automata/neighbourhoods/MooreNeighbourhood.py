from itertools import product

import numpy as np

from cellular_automata.registry import register_neighbourhood


@register_neighbourhood
class MooreNeighbourhood:
    def generate_offsets(self, ndim: int, radius: int = 1) -> np.ndarray:
        """Every cell within Chebyshev distance `radius`, except the centre (D9, #89).

        Radius 2 in 3D is the 5x5x5 cube minus the centre (124 offsets). The order is
        `itertools.product` order, so radius 1 gives the same 3**ndim - 1 offsets in the
        same order as before (rules that pick neighbours by index draw the same).
        """
        if ndim < 1:
            raise ValueError(f"dimensionality must be at least 1, got {ndim}")
        if radius < 1:
            raise ValueError(f"radius must be at least 1, got {radius}")

        offsets = [
            offset
            for offset in product(range(-radius, radius + 1), repeat=ndim)
            if any(component != 0 for component in offset)
        ]
        return np.array(offsets, dtype=np.int64)
