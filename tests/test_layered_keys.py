"""Rules given species or biofilm keys with several layers (BUG-14, TEST-4).

A layered key holds one value per layer in each cell. A rule that works per cell
treats a cell as occupied when any of its layers is set, and moves or keeps all of a
cell's layers together. The equivalence tests check that a layered key whose layers
all hold the single-layer grid gives the single-layer result in every layer.
"""

import numpy as np
import pytest

from cellular_automata.Geometry import Geometry
from cellular_automata.rules import (
    BioreactorBiofilmDetachment,
    Diffusion,
    GutDrift,
    SpeciesInteraction,
)
from cellular_automata.State import State

SEEDS = range(3)


def _geometry(size=(4, 4, 4), periodicity=""):
    return Geometry(size, axes="xyz", periodicity=periodicity)


def _state(geometry, keys, layers):
    return State(geometry, cell_keys=keys, key_layers=layers)


def _drift(geometry, speed=1):
    return GutDrift(geometry, time_step=1, drift_speed=speed, species_keys=["A", "B"])


# --- GutDrift ----------------------------------------------------------------------


def test_drift_moves_every_layer_of_a_floating_cell():
    geometry = _geometry()
    state = _state(geometry, ["floating_bacteria", "A", "B"], [1, 2, 2])
    state["A"][1, 1, 1] = [1, 0]
    state["floating_bacteria"][1, 1, 1] = 1
    state["B"][2, 2, 0] = [0, 1]  # attached

    state = _drift(geometry).apply_state(state)

    np.testing.assert_array_equal(state["A"][1, 1, 2], [1, 0])
    assert int(state["A"].sum()) == 1
    np.testing.assert_array_equal(state["B"][2, 2, 0], [0, 1])
    assert int(state["B"].sum()) == 1
    assert state["floating_bacteria"][1, 1, 2] == 1
    assert int(state["floating_bacteria"].sum()) == 1


def test_drift_into_a_cell_attached_in_one_layer_removes_the_floating_cell():
    geometry = _geometry()
    state = _state(geometry, ["floating_bacteria", "A", "B"], [1, 2, 2])
    state["A"][1, 1, 1] = [1, 1]
    state["floating_bacteria"][1, 1, 1] = 1
    state["B"][1, 1, 2] = [0, 1]  # attached in its second layer only, in the way

    state = _drift(geometry).apply_state(state)

    assert not state["A"].any()
    np.testing.assert_array_equal(state["B"][1, 1, 2], [0, 1])
    assert not state["floating_bacteria"].any()


def test_drift_keeps_the_layers_of_a_layered_floating_key():
    geometry = _geometry()
    state = _state(geometry, ["floating_bacteria", "A", "B"], [2, 1, 1])
    state["A"][1, 1, 1] = 1
    state["floating_bacteria"][1, 1, 1] = [0, 2]  # floating in one layer: the cell floats

    state = _drift(geometry).apply_state(state)

    assert state["A"][1, 1, 2] == 1 and int(state["A"].sum()) == 1
    # written back as 0/1, like a single-layer target
    np.testing.assert_array_equal(state["floating_bacteria"][1, 1, 2], [0, 1])
    assert int(state["floating_bacteria"].sum()) == 1


@pytest.mark.parametrize("periodicity", ["", "z"])
@pytest.mark.parametrize("seed", SEEDS)
def test_layered_drift_matches_single_layer_drift_in_every_layer(seed, periodicity):
    geometry = _geometry(periodicity=periodicity)
    rng = np.random.default_rng(seed)
    cells = rng.random(geometry.size)
    a = cells < 0.2
    b = (cells >= 0.2) & (cells < 0.4)
    floating = (cells < 0.4) & (rng.random(geometry.size) < 0.5)

    single = _state(geometry, ["floating_bacteria", "A", "B"], [1, 1, 1])
    layered = _state(geometry, ["floating_bacteria", "A", "B"], [2, 2, 2])
    for key, grid in (("floating_bacteria", floating), ("A", a), ("B", b)):
        single[key][...] = grid
        layered[key][...] = grid[..., None]

    single = _drift(geometry).apply_state(single)
    layered = _drift(geometry).apply_state(layered)

    for key in ("floating_bacteria", "A", "B"):
        for layer in range(2):
            np.testing.assert_array_equal(layered[key][..., layer], single[key])


# --- Diffusion ---------------------------------------------------------------------


@pytest.mark.parametrize("biofilm_layers", [[0, 1], [1, 0], [1, 1]])
@pytest.mark.parametrize("seed", SEEDS)
def test_diffusion_treats_a_cell_with_any_biofilm_layer_as_biofilm(seed, biofilm_layers):
    geometry = _geometry()
    rng = np.random.default_rng(seed)
    substrate = rng.random(geometry.size + (6,)) < 0.2
    biofilm = rng.random(geometry.size) < 0.4

    single = _state(geometry, ["substrate", "biofilm"], [6, 1])
    single["substrate"][...] = substrate
    single["biofilm"][...] = biofilm
    layered = _state(geometry, ["substrate", "biofilm"], [6, 2])
    layered["substrate"][...] = substrate
    layered["biofilm"][...] = biofilm[..., None] & np.array(biofilm_layers, dtype=bool)

    def run(state):
        rule = Diffusion(geometry, time_step=1, a=7.4, p=0.07, biofilm_key="biofilm")
        rule.rng = np.random.default_rng(seed)
        return rule.apply_state(state)["substrate"].copy()

    np.testing.assert_array_equal(run(layered), run(single))


# --- BioreactorBiofilmDetachment ---------------------------------------------------


def test_bioreactor_detachment_uses_z_not_the_layer_index():
    # probability grows with z**2 and is 0 at the wall (z = 0); 1 everywhere else here
    geometry = _geometry()
    state = _state(geometry, ["biofilm"], [2])
    state["biofilm"][...] = 1
    rule = BioreactorBiofilmDetachment(
        geometry, time_step=1, biofilm_key="biofilm", detachment_rate=1.0, scaling=1.0
    )

    state = rule.apply_state(state)

    assert state["biofilm"][:, :, 0, :].all()
    assert not state["biofilm"][:, :, 1:, :].any()


def test_bioreactor_detachment_draws_for_each_layer_on_its_own():
    # probability 0.5 at z = 1: a cell there keeps one layer and loses the other often
    geometry = _geometry(size=(6, 6, 2))
    state = _state(geometry, ["biofilm"], [2])
    state["biofilm"][...] = 1
    rule = BioreactorBiofilmDetachment(
        geometry, time_step=1, biofilm_key="biofilm", detachment_rate=0.5, scaling=1.0
    )
    rule.rng = np.random.default_rng(0)

    state = rule.apply_state(state)

    layers_left = state["biofilm"][:, :, 1, :].sum(axis=-1)
    assert (layers_left == 1).any()


# --- SpeciesInteraction ------------------------------------------------------------


def test_species_interaction_rejects_layered_species_keys():
    geometry = _geometry()
    state = _state(geometry, ["A", "B"], [1, 2])
    rule = SpeciesInteraction(geometry, time_step=1, interactions={"A": {"B": -1.0}, "B": {}})

    with pytest.raises(ValueError, match="SpeciesInteraction.*'B'.*2 layers"):
        rule.apply_state(state)
