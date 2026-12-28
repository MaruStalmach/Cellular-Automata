"""Walls and the flow axis are set once per experiment (`sim.walls`, `sim.flow_axis`).

Decision D2 (#86): `Geometry` holds the experiment's walls and flow axis, every rule
reads them from there, and a rule's own `walls` / `flow_axis` argument overrides them.
With neither set, each rule keeps its old default, so existing configs are unchanged.
"""

import numpy as np
import pytest

from cellular_automata.config.Parser import build_simulation
from cellular_automata.Geometry import Geometry
from cellular_automata.rules import (
    AntibioticEffect,
    BiofilmDetachment,
    BioreactorBiofilmDetachment,
    GutDrift,
)
from cellular_automata.State import State
from cellular_automata.util.helper_functions import random_seeds

SIZE = (4, 5, 6)


def _geometry(walls=None, flow_axis=None, periodicity=""):
    return Geometry(SIZE, axes="xyz", periodicity=periodicity, walls=walls, flow_axis=flow_axis)


def _antibiotic(geometry, **kwargs):
    return AntibioticEffect(
        geometry,
        time_step=0.01,
        bacteria_keys=["A"],
        biofilm_key="biofilm",
        effectiveness=[0.0],
        base_prob=0.1,
        **kwargs,
    )


def _bioreactor(geometry, **kwargs):
    return BioreactorBiofilmDetachment(
        geometry, time_step=1, biofilm_key="biofilm", detachment_rate=0.01, scaling=1.0, **kwargs
    )


def _protected(rule) -> np.ndarray:
    """Cells the wall protects: death probability below the unprotected value."""
    probability = rule.death_probability(np.zeros(rule.geometry.size, dtype=np.uint8))
    return probability < 0.1


# --- Geometry -------------------------------------------------------------------


def test_geometry_stores_walls_and_flow_axis():
    geometry = _geometry(walls=["x-", "x+"], flow_axis="y")

    assert geometry.walls == ["x-", "x+"]
    assert geometry.flow_axis == "y"
    assert _geometry().walls is None and _geometry().flow_axis is None


@pytest.mark.parametrize(
    "walls, match",
    [
        ("z-", "must be a list"),
        ([], "at least one wall"),
        (["q-"], "must be an axis"),
        (["z"], "must be an axis"),
        (["z-", "z-"], "listed twice"),
        (["x-"], "periodic axis"),
    ],
)
def test_geometry_rejects_bad_walls(walls, match):
    with pytest.raises(ValueError, match=match):
        _geometry(walls=walls, periodicity="x")


@pytest.mark.parametrize("flow_axis", ["w", "xy", ""])
def test_geometry_rejects_bad_flow_axis(flow_axis):
    with pytest.raises(ValueError, match="flow_axis must be one of the axes"):
        _geometry(flow_axis=flow_axis)


# --- every rule falls back to its old default ---------------------------------


def test_defaults_are_unchanged_without_walls():
    geometry = _geometry()

    assert _antibiotic(geometry).walls == [(2, -1)]  # z-
    assert _bioreactor(geometry).walls == [(2, -1)]  # z-
    assert BiofilmDetachment(geometry, 1, 0.1, 1.0).walls == [(1, -1)]  # y-
    assert GutDrift(geometry, 1, drift_speed=1, species_keys=[]).flow_axis == 2  # z


# --- the geometry's walls reach every rule, and a rule can override them ------


def test_antibiotic_wall_follows_the_geometry():
    protected = _protected(_antibiotic(_geometry(walls=["x+"])))

    assert protected[-1].all(), "the high-x face touches the wall"
    assert not protected[:-1].any(), "nothing else, including z = 0, is protected"


def test_antibiotic_own_walls_override_the_geometry():
    protected = _protected(_antibiotic(_geometry(walls=["x+"]), walls=["y-", "y+"]))

    assert protected[:, 0].all() and protected[:, -1].all()
    assert not protected[:, 1:-1].any()


def test_bioreactor_detachment_wall_follows_the_geometry():
    rule = _bioreactor(_geometry(walls=["z-", "z+"]))

    # d = distance to the nearest of the two z faces, not normalised
    d = np.minimum(np.arange(6), np.arange(6)[::-1])
    np.testing.assert_allclose(rule.chance_detachment, np.broadcast_to(0.01 * d**2, SIZE))


def test_bioreactor_detachment_own_walls_override_the_geometry():
    rule = _bioreactor(_geometry(walls=["z-", "z+"]), walls=["x-"])

    np.testing.assert_allclose(rule.chance_detachment[:, 0, 0], 0.01 * np.arange(4) ** 2)


def test_biofilm_detachment_wall_follows_the_geometry():
    geometry = _geometry(walls=["z+"])

    assert BiofilmDetachment(geometry, 1, 0.1, 1.0).walls == [(2, 1)]
    assert BiofilmDetachment(geometry, 1, 0.1, 1.0, walls=["x-"]).walls == [(0, -1)]


def test_gut_drift_moves_along_the_geometry_flow_axis():
    geometry = _geometry(flow_axis="x")
    state = State(geometry, cell_keys=["A", "floating_bacteria"])
    state["A"][1, 2, 3] = 1
    state["floating_bacteria"][1, 2, 3] = 1

    state = GutDrift(geometry, 1, drift_speed=2, species_keys=["A"]).apply_state(state)

    assert np.argwhere(state["A"]).tolist() == [[3, 2, 3]]
    assert np.argwhere(state["floating_bacteria"]).tolist() == [[3, 2, 3]]


def test_gut_drift_own_flow_axis_overrides_the_geometry():
    geometry = _geometry(flow_axis="x")
    state = State(geometry, cell_keys=["A", "floating_bacteria"])
    state["A"][1, 2, 3] = 1
    state["floating_bacteria"][1, 2, 3] = 1

    rule = GutDrift(geometry, 1, drift_speed=1, species_keys=["A"], flow_axis="y")
    state = rule.apply_state(state)

    assert np.argwhere(state["A"]).tolist() == [[1, 3, 3]]


# --- random_seeds --------------------------------------------------------------


def test_random_seeds_default_is_the_low_z_face():
    seeds = random_seeds(SIZE, n=10, value=1, rng=np.random.default_rng(0))

    assert seeds[:, :, 0].any() and not seeds[:, :, 1:].any()


def test_random_seeds_on_given_walls():
    one = random_seeds(SIZE, n=10, value=1, rng=np.random.default_rng(0), walls=["x+"])
    assert one[-1].any() and not one[:-1].any()

    two = random_seeds(SIZE, n=40, value=1, rng=np.random.default_rng(0), walls=["y-", "y+"])
    assert two[:, 0].any() and two[:, -1].any() and not two[:, 1:-1].any()


def test_random_seeds_sets_every_layer():
    seeds = random_seeds(SIZE + (2,), n=5, value=1, rng=np.random.default_rng(0))

    np.testing.assert_array_equal(seeds[..., 0], seeds[..., 1])
    assert seeds[:, :, 0].any() and not seeds[:, :, 1:].any()


# --- config --------------------------------------------------------------------


def _config(sim_extra=None, random_args_extra=None, drift_args=None):
    return {
        "sim": {
            "size": list(SIZE),
            "periodicity": "",
            "max_steps": 1,
            "render": False,
            "seed": 1,
            **(sim_extra or {}),
        },
        "state_keys": [
            {
                "name": "A",
                "random": True,
                "random_func": "random_seeds",
                "random_args": {"n": 8, "value": 1, **(random_args_extra or {})},
            },
            {"name": "floating_bacteria"},
        ],
        "rules": [
            {
                "name": "GutDrift",
                "args": {"time_step": 1, "drift_speed": 1, "species_keys": ["A"]}
                | (drift_args or {}),
            }
        ],
    }


def test_config_sim_walls_and_flow_axis_reach_the_rules_and_initialisers():
    sim = build_simulation(_config({"walls": ["x+"], "flow_axis": "y"}))

    assert sim.geometry.walls == ["x+"]
    assert sim.rules[0].flow_axis == 1
    seeded = sim.state["A"].reshape(SIZE)
    assert seeded[-1].any() and not seeded[:-1].any(), "random_seeds used sim.walls"


def test_config_random_args_walls_override_sim_walls():
    sim = build_simulation(_config({"walls": ["x+"]}, {"walls": ["y-"]}))

    seeded = sim.state["A"].reshape(SIZE)
    assert seeded[:, 0].any() and not seeded[:, 1:].any()


def test_config_without_walls_keeps_the_old_initial_state():
    sim = build_simulation(_config())
    seeded = sim.state["A"].reshape(SIZE)

    assert seeded[:, :, 0].any() and not seeded[:, :, 1:].any()
