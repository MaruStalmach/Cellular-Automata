"""Diffusion refill places only as many particles as there is room for (BUG-7)."""

import numpy as np
import pytest

from cellular_automata.Geometry import Geometry
from cellular_automata.rules import Diffusion
from cellular_automata.State import State


def _rule():
    geometry = Geometry((4, 4, 4), axes="xyz", periodicity="xy")  # 96 slots per z-layer
    return Diffusion(geometry, time_step=0.01, a=1, p=0.1)


def test_refill_with_fewer_empty_slots_than_lost_particles_does_not_raise():
    rule = _rule()
    rule.layers[...] = 1
    rule.layers[0, 0, 3, :] = 0  # 6 empty slots in the top z-layer
    rule.lost_particles = 150

    rule._restore_random()

    assert rule.layers.min() == 1
    assert rule.lost_particles == 144


def test_refill_with_no_empty_slots_keeps_the_count():
    rule = _rule()
    rule.layers[...] = 1
    rule.lost_particles = 150

    rule._restore_random()

    assert rule.lost_particles == 150


def test_refill_uses_only_the_highest_layer_with_room():
    rule = _rule()
    rule.layers[:, :, 3, :] = 1  # top layer full, so particles go to z = 2
    rule.lost_particles = 100

    rule._restore_random()

    assert rule.layers[:, :, 2, :].sum() == 96  # the whole layer: 4 * 4 * 6 slots
    assert rule.layers[:, :, :2, :].sum() == 0
    assert rule.lost_particles == 4  # placed in a later step


def test_refill_places_a_full_batch_when_there_is_room():
    geometry = Geometry((5, 5, 5), axes="xyz", periodicity="xy")
    rule = Diffusion(geometry, time_step=0.01, a=1, p=0.1)  # top layer: 150 slots
    rule.lost_particles = 130

    rule._restore_random()

    assert rule.layers[:, :, 4, :].sum() == 100
    assert rule.layers.sum() == 100
    assert rule.lost_particles == 30


# --- the refill is a model setting (D4, #87) -----------------------------------


def test_refill_threshold_is_configurable():
    geometry = Geometry((4, 4, 4), axes="xyz", periodicity="xy")
    rule = Diffusion(geometry, time_step=0.01, a=1, p=0.1, restore_threshold=7)
    rule.lost_particles = 10

    rule._restore_random()

    assert rule.layers.sum() == 7
    assert rule.lost_particles == 3


def test_refill_on_the_low_face():
    geometry = Geometry((4, 4, 4), axes="xyz", periodicity="xy")
    rule = Diffusion(geometry, time_step=0.01, a=1, p=0.1, restore_face="z-")
    rule.lost_particles = 100

    rule._restore_random()

    assert rule.layers[:, :, 0, :].sum() == 96  # the whole bottom layer
    assert rule.layers[:, :, 1:, :].sum() == 0


def test_refill_along_another_axis():
    geometry = Geometry((4, 4, 4), axes="xyz", periodicity="")
    rule = Diffusion(geometry, time_step=0.01, a=1, p=0.1, restore_face="x+")
    rule.lost_particles = 100

    rule._restore_random()

    assert rule.layers[3].sum() == 96  # the whole x = 3 layer: 4 * 4 * 6 slots
    assert rule.layers[:3].sum() == 0
    assert rule.lost_particles == 4


def test_non_periodic_edges_reflect_particles():
    """D4: a particle heading out of the grid turns around; nothing is lost at an edge."""
    geometry = Geometry((4, 4, 4), axes="xyz", periodicity="")
    # p = 0 and a huge a: keep going straight (a reversal has probability ~1e-12)
    rule = Diffusion(geometry, time_step=0.01, a=1e12, p=0.0)
    rule.rng = np.random.default_rng(0)
    state = State(geometry, cell_keys=["substrate"], key_layers=[6], dtype=np.uint8)
    state["substrate"][:, :, 3, 0] = 1  # 16 particles at the top, moving +z (slot 0)

    state = rule.apply_state(state)
    substrate = np.asarray(state["substrate"])

    assert substrate.sum() == 16 and rule.lost_particles == 0
    assert substrate[:, :, 2, 3].all(), "turned to -z (slot 3) and moved down one layer"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"restore_threshold": 0}, "restore_threshold"),
        ({"restore_threshold": 1.5}, "restore_threshold"),
        ({"restore_face": "z"}, "restore_face"),
        ({"restore_face": "q+"}, "restore_face"),
        ({"restore_face": ["z+"]}, "restore_face"),
    ],
)
def test_refill_settings_are_validated(kwargs, match):
    geometry = Geometry((4, 4, 4), axes="xyz", periodicity="")
    with pytest.raises(ValueError, match=match):
        Diffusion(geometry, time_step=0.01, a=1, p=0.1, **kwargs)
