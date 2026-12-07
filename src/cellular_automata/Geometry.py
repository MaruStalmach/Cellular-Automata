import numpy as np

from cellular_automata.Neighbourhood import Neighbourhood
from cellular_automata.neighbourhoods.MooreNeighbourhood import MooreNeighbourhood


class Geometry:
    """Represents the spatial geometry, limits, and boundary conditions of a cellular automaton grid

    Args:
        size (tuple[int, ...]): Spatial dimensions of the grid (e.g., (10, 10) or (10, 10, 10))
        axes (str): String identifier for each axis (e.g., "xy" or "xyz")
        periodicity (str): String indicating which axes have periodic (wrapping) boundaries (e.g., "xy" means both x and y wrap)
    """

    def __init__(
        self,
        size: tuple[int, ...],
        axes: str,
        periodicity: str,
        neighbourhood: Neighbourhood | None = None,
    ):
        self.periodicity = periodicity.lower()
        self.axes = axes.lower()
        self.size = size
        self.num_cells = np.prod(self.size)
        self.ndim = len(size)

        self.periodic_dims = {
            dim_idx for dim_idx, axis in enumerate(self.axes) if axis in self.periodicity
        }

        self.neighbourhood = neighbourhood or MooreNeighbourhood()
        self._offsets = self.neighbourhood.generate_offsets(self.ndim)
