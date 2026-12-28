from itertools import permutations
from json import JSONDecodeError, load
from typing import Dict

import numpy as np

from cellular_automata.Geometry import Geometry
from cellular_automata.registry import register_rule
from cellular_automata.Rule import Rule, StepContext
from cellular_automata.State import State

InteractionConfig = Dict[str, Dict[str, float]]


@register_rule
class SpeciesInteraction(Rule):
    """Species harm or help each other through their neighbours.

    ``interactions[A][B]`` is the coefficient ``c`` of A's effect on B. Coefficients are
    directional: ``c(A -> B)`` says nothing about ``c(B -> A)``, and a missing entry is 0.
    Every call, for each pair:

    - **c < 0 (A harms B):** each B dies with probability
      ``|c| * (A neighbours) / (neighbourhood size)``. With ``c = -1`` and one A among 26
      Moore neighbours that is about 4 %; only a B surrounded by A dies for certain.
    - **c > 0 (A helps B):** every *empty* cell with at least one A and one B neighbour
      gets a claim of ``c * (A neighbours)`` for B. Spawns never replace an occupied cell,
      and B can't appear where there is no A nearby.

    Deaths are applied first, but a cell freed by a death this call is not refilled
    until the next call. Each claimed empty cell goes to the species with the largest
    claim (random tie-break). With ``spawn_claim_scale=None`` it is always filled;
    otherwise it is filled with probability ``claim / spawn_claim_scale`` (capped at 1).

    A grid with no empty cells stays full: once every cell is occupied, only deaths
    (here or in other rules) change the community.

    These semantics are decisions D1 and D7 in ``docs/code-quality-plan.md`` (#88).
    """

    def __init__(
        self,
        geometry: Geometry,
        time_step: float,
        interactions: InteractionConfig,
        spawn_claim_scale: float | None = None,
    ):
        super().__init__(geometry, time_step)
        self._interactions = interactions
        self.spawn_claim_scale = spawn_claim_scale

        self.required_keys.extend(interactions.keys())

    @classmethod
    def load_json_config(cls, filepath: str):
        try:
            with open(filepath, "r", encoding="utf-8") as file:
                interaction_rules = load(file)
            return interaction_rules
        except FileNotFoundError as e:
            raise FileNotFoundError("config file not found") from e
        except JSONDecodeError as e:
            raise ValueError(e) from e

    def get_interaction(self, species_a: str, species_b: str) -> float:
        """gets interaction coeff, returns 0.0 if there's no interaction"""
        return self._interactions.get(species_a, {}).get(species_b, 0.0)

    def apply_state(self, state: State, ctx: StepContext | None = None) -> State:

        bacteria_types = list(self._interactions.keys())
        for sp in bacteria_types:
            if state[sp].shape != state.shape:
                raise ValueError(
                    f"SpeciesInteraction: species key '{sp}' has {state[sp].shape[-1]} layers; "
                    "only single-layer species keys are supported"
                )

        presence = {}
        occupied = np.zeros(state.shape, dtype=bool)
        neighbour_counts = {}
        spawns = {}
        deaths = {}

        for sp in bacteria_types:
            presence[sp] = (
                state[sp].reshape(state.shape).astype(bool)
            )  # checks presence of each species on the grid
            occupied |= presence[sp]  # mark all occupied grid spots for all species
            neighbour_counts[sp] = self.neighborhood_count(presence[sp].astype(np.uint8))

            spawns[sp] = np.zeros(
                state.shape, dtype=np.float32
            )  # how much a species sp wnats to grow on a gridspot
            deaths[sp] = np.zeros(state.shape, dtype=bool)  # defines cells to die

        empty = ~occupied

        for bact_a, bact_b in permutations(bacteria_types, 2):
            coeff = self.get_interaction(bact_a, bact_b)

            if coeff == 0.0:  # no influence on each other between species
                continue

            max_neighbors = max(1, len(getattr(self.geometry, "_offsets", [])))

            if coeff < 0:  # species are destructive
                kill_prob = np.clip(
                    abs(coeff) * (neighbour_counts[bact_a] / max_neighbors), 0.0, 1.0
                )
                killed = presence[bact_b] & (self.rng.random(state.shape) < kill_prob)
                deaths[bact_b] |= killed

            elif coeff > 0:  # species are in symbiosis
                spawns[bact_b] += (
                    empty * coeff * neighbour_counts[bact_a] * (neighbour_counts[bact_b] >= 1)
                )

        # resolving deaths from previous stes
        any_death = np.zeros(state.shape, dtype=bool)
        for sp in bacteria_types:
            any_death |= deaths[sp]
            state[sp] = (
                (presence[sp] & ~deaths[sp]).reshape(state[sp].shape).astype(state[sp].dtype)
            )

        if any_death.any():
            for flag_key in ("biofilm", "floating_bacteria"):
                if flag_key in state.keys:
                    state[flag_key][any_death] = False

        claim_grid_spot = np.stack([spawns[sp] for sp in bacteria_types], axis=-1)
        max_claim = claim_grid_spot.max(axis=-1)

        winner_idx = np.argmax(
            claim_grid_spot + self.rng.random(claim_grid_spot.shape) * 1e-6, axis=-1
        )
        any_claim = max_claim > 0

        if self.spawn_claim_scale is None:
            spawn_here = (
                empty & any_claim
            )  # if scale set to none, prob of spawn is = 1 for any claim
        else:
            spawn_probability = np.clip(max_claim / self.spawn_claim_scale, 0.0, 1.0)
            spawn_here = empty & any_claim & (self.rng.random(state.shape) < spawn_probability)

        for i, sp in enumerate(bacteria_types):
            wins = spawn_here & (winner_idx == i)
            if wins.any():
                state[sp] = np.where(wins.reshape(state[sp].shape), 1, state[sp])

        return state
