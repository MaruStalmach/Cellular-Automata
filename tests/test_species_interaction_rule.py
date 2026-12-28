import json
from pathlib import Path

import numpy as np
import pytest

from cellular_automata.Geometry import Geometry
from cellular_automata.rules.SpeciesInteraction import SpeciesInteraction
from cellular_automata.State import State


@pytest.fixture
def geometry() -> Geometry:
    return Geometry(size=(5, 5), axes="xy", periodicity="")


@pytest.fixture
def base_state(geometry: Geometry) -> State:
    return State(geometry=geometry, random=False, cell_keys=["A", "B", "C"], dtype=np.uint8)


def test_load_json_config(tmp_path: Path, geometry: Geometry):
    """tests if json is loaded correctly"""
    config_file = tmp_path / "interactions.json"
    mock_data = {"A": {"B": -0.5, "C": 0.2}}
    config_file.write_text(json.dumps(mock_data))

    rule = SpeciesInteraction(geometry=geometry, interactions={}, time_step=1000)
    loaded = rule.load_json_config(str(config_file))
    assert loaded == mock_data

    with pytest.raises(FileNotFoundError, match="config file not found"):
        SpeciesInteraction.load_json_config("nonexistent_file.json")

    bad_json_file = tmp_path / "bad.json"
    bad_json_file.write_text("{ invalid json")
    with pytest.raises(ValueError):
        SpeciesInteraction.load_json_config(str(bad_json_file))


def test_get_interaction(geometry: Geometry):
    """tests getting interaction using get_interaction"""
    interactions = {"A": {"B": -0.5}, "B": {}}
    rule = SpeciesInteraction(geometry, time_step=1000, interactions=interactions)

    assert rule.get_interaction("A", "B") == -0.5
    assert rule.get_interaction("A", "C") == 0.0  # missing val should default to 0

    # coefficients are directional (D1, #88): A -> B says nothing about B -> A
    assert rule.get_interaction("B", "A") == 0.0


# D1 (#88): a negative coefficient c(A -> B) kills each B with probability
# |c| * (A neighbours) / (neighbourhood size); a positive one spawns B only into
# empty cells next to both an A and a B. D7: a full grid stays full.


def test_destructive_interaction_kills_with_probability_per_neighbour(geometry: Geometry):
    """c = -1 and one A neighbour out of 8: an adjacent B dies 1/8 of the time; a distant B never"""
    interactions = {"A": {"B": -1.0}, "B": {}, "C": {}}
    trials = 2000
    adjacent_deaths = 0
    for seed in range(trials):
        rule = SpeciesInteraction(geometry, time_step=1000, interactions=interactions)
        rule.rng = np.random.default_rng(seed)
        state = State(geometry=geometry, cell_keys=["A", "B", "C"], dtype=np.uint8)
        state["A"][2, 2] = 1
        state["B"][2, 3] = 1  # adjacent to A
        state["B"][0, 0] = 1  # not adjacent to A

        new_state = rule.apply_state(state)

        assert new_state["A"][2, 2] == 1, "the coefficient is A -> B only, so A is never harmed"
        assert new_state["B"][0, 0] == 1, f"seed {seed}: a B with no A neighbour died"
        adjacent_deaths += int(new_state["B"][2, 3] == 0)

    # binomial(2000, 1/8): standard deviation ~0.0074, so +-0.03 is about 4 sigma
    assert adjacent_deaths / trials == pytest.approx(1 / 8, abs=0.03)


def test_destructive_interaction_is_certain_only_when_surrounded(geometry: Geometry):
    """c = -1 with every neighbour an A gives probability 1"""
    interactions = {"A": {"B": -1.0}, "B": {}, "C": {}}
    for seed in range(20):
        rule = SpeciesInteraction(geometry, time_step=1000, interactions=interactions)
        rule.rng = np.random.default_rng(seed)
        state = State(geometry=geometry, cell_keys=["A", "B", "C"], dtype=np.uint8)
        state["A"][1:4, 1:4] = 1
        state["A"][2, 2] = 0
        state["B"][2, 2] = 1

        new_state = rule.apply_state(state)

        assert new_state["B"][2, 2] == 0, f"seed {seed}: surrounded B survived"


def test_symbiotic_interaction_spawns_only_into_empty_cells(geometry: Geometry, base_state: State):
    """c = +1: B appears in every empty cell next to both an A and a B, and never replaces A"""
    interactions = {"A": {"B": 1.0}, "B": {}, "C": {}}
    rule = SpeciesInteraction(geometry, time_step=1000, interactions=interactions)
    rule.rng = np.random.default_rng(0)

    base_state["A"][2, 2] = 1
    base_state["B"][1, 1] = 1

    new_state = rule.apply_state(base_state)

    # without spawn_claim_scale every claimed empty cell is filled; the only empty
    # cells next to both (2, 2) and (1, 1) are (1, 2) and (2, 1)
    assert sorted(map(tuple, np.argwhere(new_state["B"]).tolist())) == [(1, 1), (1, 2), (2, 1)]
    assert new_state["A"][2, 2] == 1, "a spawn must not overwrite an occupied cell"
    assert not np.any((new_state["A"] == 1) & (new_state["B"] == 1))
    assert new_state["B"][0, 0] == 0, "B can't appear without an A neighbour"


def test_full_grid_stays_full(geometry: Geometry, base_state: State):
    """D7: with every cell occupied, positive interactions can't place anything"""
    interactions = {"A": {"B": 1.0}, "B": {"A": 1.0}, "C": {}}
    rule = SpeciesInteraction(geometry, time_step=1000, interactions=interactions)
    rule.rng = np.random.default_rng(0)

    checkerboard = (np.indices(geometry.size).sum(axis=0) % 2).astype(np.uint8)
    base_state["A"] = checkerboard
    base_state["B"] = 1 - checkerboard

    new_state = rule.apply_state(base_state)

    np.testing.assert_array_equal(new_state["A"], checkerboard)
    np.testing.assert_array_equal(new_state["B"], 1 - checkerboard)


def test_no_interaction_preserves_state(geometry: Geometry, base_state: State):
    """
    interaction coeff = 0
    everythign should remain unchanged
    """
    interactions = {"A": {"B": 0.0}, "B": {"A": 0.0}, "C": {}}
    rule = SpeciesInteraction(geometry, time_step=1000, interactions=interactions)

    base_state["A"][2, 2] = 1
    base_state["B"][2, 3] = 1

    new_state = rule.apply_state(base_state)

    assert new_state["A"][2, 2] == 1
    assert new_state["B"][2, 3] == 1
    assert np.sum(new_state["A"]) == 1
    assert np.sum(new_state["B"]) == 1


def test_tiebreaker(geometry: Geometry, base_state: State):
    """
    tests `np.argmax`+ noise to resolve ties between species with identical scores fot an empty cell"""

    interactions = {"A": {"B": 1.0, "C": 1.0}, "B": {}, "C": {}}
    rule = SpeciesInteraction(geometry, time_step=1000, interactions=interactions)

    base_state["A"][2, 2] = 1
    base_state["B"][1, 3] = 1
    base_state["C"][3, 3] = 1

    rule.rng = np.random.default_rng(42)
    new_state = rule.apply_state(base_state)

    b_claimed = new_state["B"][2, 3] == 1
    c_claimed = new_state["C"][2, 3] == 1

    assert b_claimed ^ c_claimed
