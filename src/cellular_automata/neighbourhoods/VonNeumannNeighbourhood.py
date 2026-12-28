from itertools import product

import numpy as np

from cellular_automata.registry import register_neighbourhood


@register_neighbourhood
class VonNeumannNeighbourhood:
    def generate_offsets(self, ndim: int, radius: int = 1) -> np.ndarray:
        """Every cell within Manhattan distance `radius`, except the centre (D9, #89).

        Radius 2 in 3D has 24 offsets. Offsets are ordered by distance; the distance-1
        ones come first in the same order as before (per axis, then -1 before +1), so
        radius 1 is unchanged.
        """
        if ndim < 1:
            raise ValueError(f"dimensionality must be at least 1, got {ndim}")
        if radius < 1:
            raise ValueError(f"radius must be at least 1, got {radius}")

        offsets = []
        for dim in range(ndim):
            for direction in (-1, 1):
                offset = [0] * ndim
                offset[dim] = direction
                offsets.append(tuple(offset))
        for distance in range(2, radius + 1):
            offsets.extend(
                offset
                for offset in product(range(-distance, distance + 1), repeat=ndim)
                if sum(abs(component) for component in offset) == distance
            )
        return np.array(offsets, dtype=np.int64)
