import numpy as np

from cellular_automata.registry import register_rule
from cellular_automata.Rule import Rule, StepContext, require_3d
from cellular_automata.State import State


@register_rule
class BioreactorBiofilmDetachment(Rule):
    """the closer the biofilm is to the wall of the gut, the harder it is for it to get detached
    moves detached cells from biofilm layer to detached bacteria layer"""

    def __init__(
        self, geometry, time_step: float, biofilm_key: str, detachment_rate: float, scaling: float
    ):
        super().__init__(geometry, time_step)
        require_3d(type(self).__name__, geometry)
        self.detachment_probability = detachment_rate * scaling

        self.target_key = biofilm_key
        self.required_keys.append(self.target_key)

    def apply_state(self, state: State, ctx: StepContext | None = None) -> State:
        biofilm_grid = state[self.target_key].copy()
        z_indices = np.arange(self.geometry.size[-1])
        # chooses the chance of detachment based on the distance from the wall of the gut
        # TODO: check the distance to the wall at both sides
        chance_detachment = np.clip(self.detachment_probability * (z_indices**2), 0.0, 1.0)
        if biofilm_grid.ndim == self.geometry.ndim + 1:
            # layered key: z is the second-to-last axis, each layer detaches on its own
            chance_detachment = chance_detachment[:, None]

        chances = self.rng.random(biofilm_grid.shape)

        # checks for biofilm on square and checks the prob of detachment
        detached_mask = (biofilm_grid > 0) & (chances < chance_detachment)
        biofilm_grid[detached_mask] = 0

        state[self.target_key] = biofilm_grid

        return state
