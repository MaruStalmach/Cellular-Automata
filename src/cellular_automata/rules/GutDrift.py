import numpy as np

from cellular_automata.registry import register_rule
from cellular_automata.Rule import Rule, StepContext, require_3d
from cellular_automata.State import State


@register_rule
class GutDrift(Rule):
    """Moves floating bacteria along the flow axis by `drift_speed` cells per call.

    The flow axis is the rule's `flow_axis`, else the config's `sim.flow_axis`, else the
    last axis (z in 3D). A positive `drift_speed` moves towards higher indices. On a
    non-periodic flow axis, cells pushed past the end leave the grid; on a periodic one
    they wrap around.

    Species and target keys may have several layers. A cell floats when any layer of
    the target key is set, and is attached when any layer of a species key is set and
    it doesn't float; a floating cell moves with all of its layers. The target key is
    written back as 0/1: a single-layer target holds 1 in each floating cell, and a
    layered target holds 1 in each layer that was set before the move.
    """

    def __init__(
        self,
        geometry,
        time_step: float,
        drift_speed: int,
        species_keys: list,
        target_key: str = "floating_bacteria",
        flow_axis: str | None = None,
    ):
        super().__init__(geometry, time_step)
        require_3d(type(self).__name__, geometry)
        self.drift_speed = drift_speed
        self.species_keys = species_keys
        self.target_key = target_key  # target key for the layer to be drifted
        self.flow_axis = geometry.resolve_flow_axis(flow_axis, "GutDrift")

        self.required_keys.append(target_key)
        self.required_keys.extend(species_keys)

    def _shift_along_flow(self, grid: np.ndarray) -> np.ndarray:
        axis = self.flow_axis

        if axis in self.geometry.periodic_dims:
            return np.roll(grid, shift=self.drift_speed, axis=axis)

        shifted = np.zeros_like(grid)
        if self.drift_speed > 0:
            src = [slice(None)] * grid.ndim
            dst = [slice(None)] * grid.ndim
            src[axis] = slice(0, grid.shape[axis] - self.drift_speed)
            dst[axis] = slice(self.drift_speed, grid.shape[axis])
        else:
            shift = abs(self.drift_speed)
            src = [slice(None)] * grid.ndim
            dst = [slice(None)] * grid.ndim
            src[axis] = slice(shift, grid.shape[axis])
            dst[axis] = slice(0, grid.shape[axis] - shift)

        shifted[tuple(dst)] = grid[tuple(src)]
        return shifted

    def apply_state(self, state: State, ctx: StepContext | None = None) -> State:
        if self.drift_speed == 0:
            return state

        # cells with floating bacteria (in any layer of the target key)
        target_grid = state[self.target_key]
        floating_mask = self._cell_mask(target_grid.astype(bool))

        # cells with attached bacteria (in any layer of any species key)
        attached_mask = np.zeros(self.geometry.size, dtype=bool)
        for sp in self.species_keys:
            attached_mask |= self._cell_mask(state[sp].astype(bool)) & ~floating_mask

        shifted_floating_mask = self._shift_along_flow(floating_mask.astype(np.uint8)).astype(bool)
        surviving_floating_mask = shifted_floating_mask & ~attached_mask

        for species_key in self.species_keys:
            grid = state[species_key]

            mask = (
                floating_mask[..., None] if grid.ndim == floating_mask.ndim + 1 else floating_mask
            )
            survive_mask = (
                surviving_floating_mask[..., None]
                if grid.ndim == surviving_floating_mask.ndim + 1
                else surviving_floating_mask
            )

            floating_species = np.where(mask, grid, 0)
            attached_species = np.where(mask, 0, grid)

            shifted_floating_species = self._shift_along_flow(floating_species)
            surviving_shifted_species = np.where(survive_mask, shifted_floating_species, 0)

            state[species_key] = np.maximum(attached_species, surviving_shifted_species)

        if target_grid.ndim == floating_mask.ndim + 1:
            # a layered target key moves like a species key, keeping which layers are set;
            # it is 0 outside floating cells, so the whole grid can be shifted
            shifted_target = self._shift_along_flow(target_grid.astype(bool))
            surviving_target = surviving_floating_mask[..., None] & shifted_target
            state[self.target_key] = surviving_target.astype(target_grid.dtype)
        else:
            state[self.target_key] = surviving_floating_mask.astype(target_grid.dtype)

        return state
