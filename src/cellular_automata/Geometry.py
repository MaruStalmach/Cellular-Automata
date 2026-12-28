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
        walls (list[str] | None): Grid faces that are walls, each an axis letter and a side:
            "z-" is the low-z face (index 0), "z+" the high-z face. Rules that need a wall
            use these unless they are given their own `walls`; None leaves every rule on its
            own default. Walls can't be on a periodic axis.
        flow_axis (str | None): Axis letter that flow-driven rules (`GutDrift`) move along,
            unless they are given their own; None leaves them on their default (the last axis).
    """

    def __init__(
        self,
        size: tuple[int, ...],
        axes: str,
        periodicity: str,
        neighbourhood: Neighbourhood | None = None,
        radius: int = 1,
        walls: list[str] | None = None,
        flow_axis: str | None = None,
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

        self.walls: list[str] | None = None
        if walls is not None:
            self.parse_walls(walls, "Geometry")
            self.walls = list(walls)
        self.flow_axis: str | None = None
        if flow_axis is not None:
            self.axis_index(flow_axis, "Geometry: flow_axis")
            self.flow_axis = flow_axis

    def axis_index(self, axis: str, owner: str) -> int:
        """Index of the axis named by `axis` (e.g. "z"); ValueError names `owner`."""
        if not (isinstance(axis, str) and len(axis) == 1 and axis in self.axes):
            raise ValueError(f"{owner} must be one of the axes {self.axes!r}, got {axis!r}")
        return self.axes.index(axis)

    def parse_walls(self, walls, owner: str) -> list[tuple[int, int]]:
        """Turn wall names such as "y-" (the low-y face) into (axis index, side) pairs.

        The side is -1 for the low face (index 0) and +1 for the high face. Error
        messages start with `owner`.
        """
        if isinstance(walls, str):
            raise ValueError(f"{owner}: walls must be a list, e.g. [{walls!r}]")
        walls = list(walls)
        if not walls:
            raise ValueError(f"{owner}: walls must name at least one wall")
        parsed: list[tuple[int, int]] = []
        for wall in walls:
            if not (
                isinstance(wall, str)
                and len(wall) == 2
                and wall[0] in self.axes
                and wall[1] in "+-"
            ):
                raise ValueError(
                    f"{owner}: wall {wall!r} must be an axis of {self.axes!r} "
                    "followed by '-' (low face) or '+' (high face), e.g. 'y-'"
                )
            axis = self.axes.index(wall[0])
            if axis in self.periodic_dims:
                raise ValueError(
                    f"{owner}: wall {wall!r} is on the periodic axis {wall[0]!r}, "
                    "which has no faces"
                )
            side = -1 if wall[1] == "-" else 1
            if (axis, side) in parsed:
                raise ValueError(f"{owner}: wall {wall!r} is listed twice")
            parsed.append((axis, side))
        return parsed

    def resolve_walls(self, walls, default, owner: str) -> list[tuple[int, int]]:
        """The walls a rule uses: its own `walls` if given, else the geometry's, else `default`."""
        if walls is None:
            walls = self.walls if self.walls is not None else default
        return self.parse_walls(walls, owner)

    def resolve_flow_axis(self, flow_axis: str | None, owner: str) -> int:
        """The axis a flow rule uses: its own if given, else the geometry's, else the last axis."""
        if flow_axis is None:
            flow_axis = self.flow_axis
        if flow_axis is None:
            return self.ndim - 1
        return self.axis_index(flow_axis, f"{owner}: flow_axis")

    def wall_distances(self, walls: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """Distance in cells from every cell to its nearest wall, and that wall's index (int8).

        `walls` are (axis, side) pairs from `parse_walls`. On a tie the wall listed first wins.
        """
        size = self.size
        distance = np.full(size, np.iinfo(np.int32).max, dtype=np.int32)
        nearest = np.zeros(size, dtype=np.int8)
        for wall_index, (axis, side) in enumerate(walls):
            index = np.arange(size[axis], dtype=np.int32)
            along = index if side < 0 else size[axis] - 1 - index
            shape = [1] * len(size)
            shape[axis] = -1
            closer = along.reshape(shape) < distance  # strictly closer, so ties stay put
            distance = np.where(closer, along.reshape(shape), distance)
            nearest[closer] = wall_index
        return distance, nearest
