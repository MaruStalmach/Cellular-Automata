import numpy as np

from cellular_automata.registry import register_rule
from cellular_automata.Rule import Rule, StepContext, require_3d
from cellular_automata.State import State


@register_rule
class BioreactorBiofilmDetachment(Rule):
    """Biofilm detaches more easily the farther it is from the wall; detached cells are removed.

    A biofilm cell detaches with probability ``detachment_rate * scaling * d**2`` (capped
    at 1), where ``d`` is its distance to the nearest wall in grid cells, so cells
    touching a wall never detach. Unlike ``BiofilmDetachment``, ``d`` is not normalised,
    and detached cells are deleted rather than moved to a floating key (decision D3: the
    two rules stay separate).

    A layered biofilm key detaches each layer on its own.

    args:
    - biofilm_key - the key to detach from
    - detachment_rate, scaling - their product is the probability at ``d = 1``
    - walls - wall faces such as ["z-"] (the low-z face) or ["z-", "z+"]. Default: the
      config's `sim.walls`, or the low face of the last axis (["z-"] in 3D) if it sets none
    """

    def __init__(
        self,
        geometry,
        time_step: float,
        biofilm_key: str,
        detachment_rate: float,
        scaling: float,
        walls: list[str] | None = None,
    ):
        super().__init__(geometry, time_step)
        require_3d(type(self).__name__, geometry)
        self.detachment_probability = detachment_rate * scaling

        self.target_key = biofilm_key
        self.required_keys.append(self.target_key)

        self.walls = geometry.resolve_walls(
            walls, [f"{geometry.axes[-1]}-"], "BioreactorBiofilmDetachment"
        )
        distance, _ = geometry.wall_distances(self.walls)
        self.chance_detachment = np.clip(
            self.detachment_probability * (distance.astype(np.int64) ** 2), 0.0, 1.0
        )

    def apply_state(self, state: State, ctx: StepContext | None = None) -> State:
        biofilm_grid = state[self.target_key].copy()
        chance_detachment = self.chance_detachment
        if biofilm_grid.ndim == self.geometry.ndim + 1:
            # layered key: each layer detaches on its own
            chance_detachment = chance_detachment[..., None]

        chances = self.rng.random(biofilm_grid.shape)

        # checks for biofilm on square and checks the prob of detachment
        detached_mask = (biofilm_grid > 0) & (chances < chance_detachment)
        biofilm_grid[detached_mask] = 0

        state[self.target_key] = biofilm_grid

        return state
