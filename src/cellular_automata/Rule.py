from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from cellular_automata.Geometry import Geometry
from cellular_automata.State import State


@dataclass(frozen=True)
class StepContext:
    """What a rule may know about the run it is part of, passed to apply_state."""

    step_no: int
    max_steps: int


def require_3d(rule_name: str, geometry: Geometry) -> None:
    """Raise ValueError unless `geometry` is 3D (for rules written for 3D grids only)."""
    if geometry.ndim != 3:
        raise ValueError(f"{rule_name} only works on 3D grids, got {geometry.ndim}D")


class Rule(ABC):
    """Base class for rules. Subclasses must implement `apply_state`."""

    def __init__(self, geometry: Geometry, time_step: float):
        if not (np.isfinite(time_step) and time_step > 0):
            raise ValueError(
                f"{type(self).__name__}: time_step must be finite and > 0, got {time_step!r}"
            )
        self.geometry = geometry
        self.dt = time_step
        self.required_keys: list[str] = []
        # replaced by a seeded generator when the rule joins a CellularAutomaton
        self.rng = np.random.default_rng()

    def _cell_mask(self, grid: np.ndarray) -> np.ndarray:
        if grid.ndim == self.geometry.ndim + 1:
            return np.any(grid > 0, axis=-1)
        return grid > 0

    def _shift_for_offset(self, grid: np.ndarray, offset: tuple[int, ...]) -> np.ndarray:
        """Return `result` with `result[i] == grid[i + offset]` (the neighbour at `offset`).

        Periodic axes wrap around; on non-periodic axes cells past the edge read as 0.
        """
        shifted = grid

        for axis, shift in enumerate(offset):
            if shift != 0 and axis in self.geometry.periodic_dims:
                shifted = np.roll(shifted, shift=-shift, axis=axis)

        non_periodic_axes = [
            axis for axis in range(self.geometry.ndim) if axis not in self.geometry.periodic_dims
        ]
        if non_periodic_axes:
            pad_width = [(0, 0)] * shifted.ndim
            for axis in non_periodic_axes:
                pad = abs(offset[axis])
                pad_width[axis] = (pad, pad)
            shifted = np.pad(shifted, pad_width, mode="constant")

            slices = []
            for axis, shift in enumerate(offset):
                if axis in self.geometry.periodic_dims:
                    slices.append(slice(None))
                else:
                    start = abs(shift) + shift
                    stop = start + grid.shape[axis]
                    slices.append(slice(start, stop))
            shifted = shifted[tuple(slices)]

        return shifted

    def _neighbour_coords(self, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Neighbours of each cell in `coords` (shape (n, ndim)), in offset order.

        Returns `targets` (n, k, ndim) and `valid` (n, k): periodic axes wrap, and a
        neighbour past a closed edge is invalid (its coordinates are clipped so they
        can still be used as an index).
        """
        offsets = np.asarray(self.geometry._offsets, dtype=np.intp)
        targets = coords[:, None, :].astype(np.intp) + offsets[None, :, :]
        valid = np.ones(targets.shape[:2], dtype=bool)
        for axis, size in enumerate(self.geometry.size):
            if axis in self.geometry.periodic_dims:
                targets[..., axis] %= size
            else:
                valid &= (targets[..., axis] >= 0) & (targets[..., axis] < size)
                np.clip(targets[..., axis], 0, size - 1, out=targets[..., axis])
        return targets, valid

    def _pick_uniform(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each row of the boolean `candidates`, the column of one True picked uniformly.

        Returns `(column, has_any)`; `column` is meaningless where `has_any` is False.
        Draws one random number per row.
        """
        counts = candidates.sum(axis=1)
        draws = (self.rng.random(candidates.shape[0]) * counts).astype(np.intp)
        cumulative = np.cumsum(candidates, axis=1, dtype=np.int32)
        column = np.argmax(cumulative > draws[:, None], axis=1)
        return column, counts > 0

    def _first_claims(self, targets: np.ndarray) -> np.ndarray:
        """Indices into `targets` (flat cell indices) of one uniformly chosen claim per cell."""
        order = self.rng.permutation(targets.size)
        _, first = np.unique(targets[order], return_index=True)
        return order[first]

    def _layer_count(self, grid: np.ndarray) -> np.ndarray:
        """Per-cell amount that `neighborhood_count` sums over the neighbours.

        Asymmetric on purpose: a multi-layer key (one extra trailing axis) counts its
        occupied layers, so a layer holding 7 counts as 1; a single-layer key is taken
        by value, so a cell holding 10 counts as 10. Pinned by
        `test_neighborhood_count_does_not_overflow_on_single_layer_values`.
        """
        if grid.ndim == self.geometry.ndim + 1:
            return (grid > 0).sum(axis=-1)
        return grid.astype(np.int32, copy=False)

    def neighborhood_count(self, grid: np.ndarray):
        """Sum `_layer_count` over each cell's neighbours (the cell itself excluded).

        Multi-layer keys contribute occupied layers; single-layer keys contribute their
        values (see `_layer_count`).
        """
        dim_count = self._layer_count(grid)
        # int32: a 3D Moore neighbourhood of a 6-layer key holds up to 156 particles
        count = np.zeros_like(dim_count, dtype=np.int32)
        for offset in self.geometry._offsets:
            count += self._shift_for_offset(dim_count, tuple(int(value) for value in offset))
        return count

    @abstractmethod
    def apply_state(self, state: State, ctx: StepContext | None = None) -> State:
        """Apply the rule to the whole state and return it. Every rule must implement this.

        `ctx` describes the current step; CellularAutomaton always passes it, and rules
        that don't need it may be called without it (e.g. in tests).
        """
