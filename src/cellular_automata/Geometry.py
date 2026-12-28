import numpy as np

from cellular_automata.Neighbourhood import Neighbourhood
from cellular_automata.neighbourhoods.MooreNeighbourhood import MooreNeighbourhood


class Geometry:
    """Represents the spatial geometry, limits, and boundary conditions of a cellular automaton grid

    Args:
        size (tuple[int, ...]): Spatial dimensions of the grid (e.g., (10, 10) or (10, 10, 10))
        axes (str): String identifier for each axis (e.g., "xy" or "xyz")
        periodicity (str): Axes with periodic (wrapping) boundaries (e.g., "xy" means both x and y wrap); every letter must be one of `axes`, otherwise ValueError
        radius (int): Neighbourhood radius; every cell within it is a neighbour (Moore:
            Chebyshev distance, von Neumann: Manhattan distance). Default 1
    """

    def __init__(
        self,
        size: tuple[int, ...],
        axes: str,
        periodicity: str,
        neighbourhood: Neighbourhood | None = None,
        radius: int = 1,
    ):
        self.periodicity = periodicity.lower()
        self.axes = axes.lower()
        if len(self.axes) != len(size):
            raise ValueError(f"axes {axes!r} need one letter per dimension of size {tuple(size)}")
        unknown = sorted(set(self.periodicity) - set(self.axes))
        if unknown:
            raise ValueError(
                f"periodicity {periodicity!r} has letters {''.join(unknown)!r} "
                f"not in axes {self.axes!r}"
            )
        self.size = size
        self.num_cells = np.prod(self.size)
        self.ndim = len(size)

        self.periodic_dims = {
            dim_idx for dim_idx, axis in enumerate(self.axes) if axis in self.periodicity
        }

        if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 1:
            raise ValueError(f"radius must be a whole number >= 1, got {radius!r}")
        self.radius = int(radius)
        self.neighbourhood = neighbourhood or MooreNeighbourhood()
        self._offsets = self.neighbourhood.generate_offsets(self.ndim, radius=self.radius)
