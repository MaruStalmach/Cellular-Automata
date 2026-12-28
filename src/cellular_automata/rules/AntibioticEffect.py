import numpy as np

from cellular_automata.Geometry import Geometry
from cellular_automata.registry import register_rule
from cellular_automata.Rule import Rule, StepContext
from cellular_automata.State import State

# the time step base_prob was calibrated for (the bioreactor Diffusion dt)
DEFAULT_REFERENCE_TIME_STEP = 0.01


@register_rule
class AntibioticEffect(Rule):
    """Kill bacteria with a probability that biofilm and the wall protect against.

    While the dose is active (steps `inoculation_start` to `inoculation_end`), a
    cell of species i dies with probability

        base_prob * (time_step / reference_time_step) * (1 + effectiveness[i])
        / (1 + protecting_neighbours / (neighbourhood size + 1))

    where protecting_neighbours counts biofilm neighbours plus, in a layer touching
    a wall, the wall cells the neighbourhood reaches past that face.

    args:
    - bacteria_keys, effectiveness - one effectiveness per key, each >= -1
      (-1: the antibiotic has no effect on that species)
    - biofilm_key - key whose cells protect their neighbours
    - base_prob - death probability per `reference_time_step` with no protection
    - reference_time_step - the time step base_prob is calibrated for
    - inoculation_start, inoculation_end - dosing window in steps (end
      exclusive; None means until the end of the run)
    - walls - wall faces such as ["z-"] (the low-z face). Default: the config's
      `sim.walls`, or the low face of the last axis (["z-"] in 3D) if it sets none
    """

    def __init__(
        self,
        geometry: Geometry,
        time_step: float,
        bacteria_keys: list[str],
        biofilm_key: str,
        effectiveness: list[float],
        base_prob: float = 0.01,
        inoculation_start: int = 0,
        inoculation_end: int | None = None,
        reference_time_step: float = DEFAULT_REFERENCE_TIME_STEP,
        walls: list[str] | None = None,
    ):
        super().__init__(geometry, time_step)
        if len(bacteria_keys) != len(effectiveness):
            raise ValueError(
                f"AntibioticEffect: {len(bacteria_keys)} bacteria_keys but "
                f"{len(effectiveness)} effectiveness values; give one per key"
            )
        if any(value < -1 for value in effectiveness):
            raise ValueError(
                f"AntibioticEffect: effectiveness values must be >= -1, got {effectiveness}"
            )
        self.bacteria_keys = bacteria_keys
        self.biofilm_key = biofilm_key
        self.required_keys.extend([*bacteria_keys, biofilm_key])
        self.effectiveness = effectiveness
        self.base_prob = base_prob
        self.scale = time_step / reference_time_step
        self.start = inoculation_start
        self.end = inoculation_end
        self.walls = geometry.resolve_walls(walls, [f"{geometry.axes[-1]}-"], "AntibioticEffect")
        # for each wall: the face layer it touches, and how many neighbour offsets
        # reach past that face into the wall
        self.wall_faces: list[tuple[tuple[slice | int, ...], int]] = []
        for axis, side in self.walls:
            face: list[slice | int] = [slice(None)] * geometry.ndim
            face[axis] = 0 if side < 0 else -1
            reaching = sum(1 for offset in geometry._offsets if offset[axis] * side > 0)
            self.wall_faces.append((tuple(face), reaching))
        self.neighbourhood_size = len(geometry._offsets) + 1

    def death_probability(self, biofilm: np.ndarray) -> np.ndarray:
        """Per-cell death probability for effectiveness 0, given the biofilm grid."""
        protecting = self.neighborhood_count(biofilm).astype(np.float64)
        for face, reaching in self.wall_faces:
            protecting[face] += reaching
        return self.base_prob * self.scale / (1 + protecting / self.neighbourhood_size)

    def apply_state(self, state: State, ctx: StepContext | None = None):
        if ctx is None:
            raise ValueError(
                "AntibioticEffect needs the step context (ctx) to know the dose window"
            )
        end = ctx.max_steps if self.end is None else self.end
        if ctx.step_no < self.start or ctx.step_no >= end:
            return state
        death_prob = self.death_probability(state[self.biofilm_key])
        for key, effectiveness in zip(self.bacteria_keys, self.effectiveness, strict=True):
            bacteria = state[key].copy()
            bacteria_mask = self._cell_mask(bacteria)
            rolls = self.rng.random(bacteria_mask.shape)
            died = bacteria_mask & (rolls < death_prob * (1 + effectiveness))
            bacteria[died] = 0
            state[key] = bacteria
        return state
