import warnings

import numpy as np
import pytest

from cellular_automata.Geometry import Geometry
from cellular_automata.State import State
from cellular_automata.tracking.StateTracker import StateTracker, TrackedStatePlayback


def test_state_tracker_round_trip_and_playback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    geometry = Geometry((2, 2, 2), axes="xyz", periodicity="")
    state = State(
        geometry=geometry,
        random=False,
        cell_keys=["alive", "substrate"],
        key_layers=[1, 2],
    )

    state["alive"][...] = np.array([[[0, 1], [1, 0]], [[1, 0], [0, 1]]], dtype=np.uint8)
    state["substrate"][...] = np.array(
        [
            [[[1, 0], [0, 1]], [[0, 1], [1, 0]]],
            [[[0, 1], [1, 0]], [[1, 0], [0, 1]]],
        ],
        dtype=np.uint8,
    )

    tracker = StateTracker(list(state.keys))
    tracker.record_step(state, 0)

    state["alive"][...] = 1 - state["alive"]
    state["substrate"][...] = 1 - state["substrate"]
    tracker.record_step(state, 1)

    tracker.save("demo")

    loaded = StateTracker.load("demo")

    restored = loaded.to_state(1, geometry=geometry)
    assert np.array_equal(restored["alive"], state["alive"])
    assert np.array_equal(restored["substrate"], state["substrate"])

    playback = TrackedStatePlayback(loaded, step_no=0, geometry=geometry)

    first_frame = playback(step=False)
    second_frame = playback()

    assert first_frame.shape == (2, 2, 2, 2)
    assert second_frame.shape == (2, 2, 2, 2)
    assert np.array_equal(first_frame[0], tracker.history["alive"][0])
    assert np.array_equal(second_frame[0], tracker.history["alive"][1])
    assert np.array_equal(second_frame[1], tracker.history["substrate"][1].max(axis=-1))


def _two_key_state():
    geometry = Geometry((2, 2, 2), axes="xyz", periodicity="")
    return State(geometry=geometry, random=False, cell_keys=["alive", "substrate"])


def test_tracker_records_only_its_keys():
    state = _two_key_state()
    tracker = StateTracker(["alive"])

    tracker.record_step(state, 0)

    assert list(tracker.history) == ["alive"]
    assert len(tracker.history["alive"]) == 1


def test_save_and_load_resolve_paths_the_same_way(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state = _two_key_state()
    tracker = StateTracker(["alive"])
    tracker.record_step(state, 0)

    for name in [str(tmp_path / "absolute.npz"), "nested/run", "plain"]:
        tracker.save(name)
        assert len(StateTracker.load(name).history["alive"]) == 1


def test_sim_saves_partial_history_on_demand(tmp_path):
    from cellular_automata.rules.GameOfLife3D import GameOfLife3D
    from cellular_automata.Sim import CellularAutomaton

    geometry = Geometry((3, 3, 3), axes="xyz", periodicity="")
    output = tmp_path / "partial.npz"
    ca = CellularAutomaton(
        geometry,
        [GameOfLife3D(geometry, time_step=1)],
        max_steps=10,
        tracker=StateTracker(["alive"]),
        output_filename=str(output),
    )
    ca.step()

    ca.save_tracker()

    assert len(StateTracker.load(str(output)).history["alive"]) == 2


# --- record_every (BUG-10) ---------------------------------------------------------


def _gol_sim(tracker, max_steps):
    from cellular_automata.rules import GameOfLife3D
    from cellular_automata.Sim import CellularAutomaton

    geometry = Geometry((3, 3, 3), axes="xyz", periodicity="")
    return CellularAutomaton(
        geometry,
        [GameOfLife3D(geometry, time_step=1)],
        tracker=tracker,
        max_steps=max_steps,
        seed=0,
        output_filename="run",
    )


def test_record_every_keeps_every_nth_step_and_the_last():
    tracker = StateTracker(["alive"], record_every=3)
    sim = _gol_sim(tracker, max_steps=7)

    while sim.step() == 0:
        pass

    assert tracker.steps == [0, 3, 6, 7]
    assert len(tracker.history["alive"]) == 4


def test_record_every_one_records_every_step():
    tracker = StateTracker(["alive"])
    sim = _gol_sim(tracker, max_steps=4)

    while sim.step() == 0:
        pass

    assert tracker.steps == [0, 1, 2, 3, 4]


def test_saving_an_interrupted_run_records_the_current_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracker = StateTracker(["alive"], record_every=10)
    sim = _gol_sim(tracker, max_steps=100)
    for _ in range(4):
        sim.step()

    sim.save_tracker()

    assert tracker.steps == [0, 4]
    np.testing.assert_array_equal(tracker.history["alive"][-1], sim.state["alive"])


def test_recorded_steps_survive_a_save_and_load(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracker = StateTracker(["alive"], record_every=2)
    sim = _gol_sim(tracker, max_steps=5)
    while sim.step() == 0:
        pass

    loaded = StateTracker.load("run")

    assert loaded.steps == [0, 2, 4, 5]
    assert loaded.record_every == 2


def test_files_without_recorded_steps_load_as_every_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    np.savez_compressed(tmp_path / "old.npz", alive=np.zeros((3, 2, 2, 2), dtype=np.uint8))

    loaded = StateTracker.load(str(tmp_path / "old.npz"))

    assert loaded.steps == [0, 1, 2]


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
def test_record_every_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="record_every"):
        StateTracker(["alive"], record_every=value)


# --- step lookups with record_every > 1 (BUG-13) -------------------------------------


def _tracker_with_steps(steps):
    """A tracker whose recorded `alive` frame at each step is filled with the step number."""
    state = _two_key_state()
    tracker = StateTracker(["alive"])
    for step in steps:
        state["alive"][...] = step
        tracker.steps.append(step)
        tracker.history["alive"].append(state["alive"].copy())
    tracker.geometry = state.geometry
    tracker.key_layers["alive"] = 1
    return tracker


def test_frame_and_state_look_up_the_simulation_step():
    tracker = _tracker_with_steps([0, 5, 10, 12])

    assert np.all(tracker.frame(10)["alive"] == 10)
    assert np.all(tracker.frame(12)["alive"] == 12)
    assert np.all(tracker.to_state(5)["alive"] == 5)
    assert np.all(tracker.to_renderer_frame(0) == 0)


def test_minus_one_is_the_last_recorded_frame():
    tracker = _tracker_with_steps([0, 5, 10, 12])

    assert np.all(tracker.frame()["alive"] == 12)
    assert np.all(tracker.to_state(-1)["alive"] == 12)


@pytest.mark.parametrize("step", [1, 2, 11, 13, -2])
def test_looking_up_an_unrecorded_step_raises(step):
    tracker = _tracker_with_steps([0, 5, 10, 12])

    with pytest.raises(ValueError, match=f"step {step} was not recorded"):
        tracker.frame(step)


def test_playback_starts_at_a_step_and_strides_over_recorded_frames():
    tracker = _tracker_with_steps([0, 5, 10, 12])
    playback = TrackedStatePlayback(tracker, step_no=5, stride=2)

    assert np.all(playback(step=False) == 5)
    assert np.all(playback() == 12)
    assert playback.step_no == 12
    # stays on the last frame
    assert np.all(playback() == 12)


def test_playback_stride_one_visits_every_recorded_frame():
    tracker = _tracker_with_steps([0, 5, 10, 12])
    playback = TrackedStatePlayback(tracker)

    seen = [playback.step_no] + [(playback(), playback.step_no)[1] for _ in range(3)]

    assert seen == [0, 5, 10, 12]


# --- save/load edge cases (BUG-17) ---------------------------------------------------


def test_a_run_with_zero_steps_still_saves_its_start(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracker = StateTracker(["alive"])
    sim = _gol_sim(tracker, max_steps=0)

    assert sim.step() == -1

    loaded = StateTracker.load("run")
    assert loaded.steps == [0]
    np.testing.assert_array_equal(loaded.history["alive"][0], sim.state["alive"])


def test_load_needs_a_file_name():
    with pytest.raises(TypeError):
        StateTracker.load()  # type: ignore[call-arg]


def test_the_neighbourhood_survives_a_save_and_load(tmp_path):
    from cellular_automata.neighbourhoods.VonNeumannNeighbourhood import VonNeumannNeighbourhood

    geometry = Geometry(
        (2, 2, 2), axes="xyz", periodicity="", neighbourhood=VonNeumannNeighbourhood()
    )
    state = State(geometry=geometry, random=False, cell_keys=["alive"])
    tracker = StateTracker(["alive"])
    tracker.record_step(state, 0)
    tracker.save(str(tmp_path / "vn.npz"))

    loaded = StateTracker.load(str(tmp_path / "vn.npz"))

    assert isinstance(loaded.geometry.neighbourhood, VonNeumannNeighbourhood)


def test_files_without_a_neighbourhood_load_as_moore(tmp_path):
    import json

    from cellular_automata.neighbourhoods.MooreNeighbourhood import MooreNeighbourhood

    metadata = {"geometry_size": [2, 2, 2], "geometry_axes": "xyz", "keys": ["alive"]}
    np.savez_compressed(
        tmp_path / "old.npz",
        __state_tracker_metadata__=np.array(json.dumps(metadata)),
        alive=np.zeros((1, 2, 2, 2), dtype=np.uint8),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = StateTracker.load(str(tmp_path / "old.npz"))

    assert isinstance(loaded.geometry.neighbourhood, MooreNeighbourhood)


def test_steps_after_the_end_do_not_save_again(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracker = StateTracker(["alive"])
    saves = []
    monkeypatch.setattr(tracker, "save", lambda filename: saves.append(filename))
    sim = _gol_sim(tracker, max_steps=2)
    while sim.step() == 0:
        pass

    for _ in range(3):
        assert sim.step() == -1

    assert saves == ["run"]


def _save_with_neighbourhood(tmp_path, neighbourhood):
    geometry = Geometry((2, 2, 2), axes="xyz", periodicity="", neighbourhood=neighbourhood)
    state = State(geometry=geometry, random=False, cell_keys=["alive"])
    tracker = StateTracker(["alive"])
    tracker.record_step(state, 0)
    tracker.save(str(tmp_path / "n.npz"))
    return StateTracker.load(str(tmp_path / "n.npz"))


def test_an_unregistered_neighbourhood_loads_as_moore_with_a_warning(tmp_path):
    from cellular_automata.neighbourhoods.MooreNeighbourhood import MooreNeighbourhood
    from cellular_automata.neighbourhoods.VonNeumannNeighbourhood import VonNeumannNeighbourhood

    class Unregistered(VonNeumannNeighbourhood):
        pass

    with pytest.warns(UserWarning, match="neighbourhood"):
        loaded = _save_with_neighbourhood(tmp_path, Unregistered())

    assert type(loaded.geometry.neighbourhood) is MooreNeighbourhood


def test_a_neighbourhood_registered_under_an_alias_survives_a_save_and_load(tmp_path):
    from cellular_automata.registry import NEIGHBOURHOODS

    class AliasedNeighbourhood:
        def generate_offsets(self, ndim, radius=1):
            return np.array([[radius] + [0] * (ndim - 1)], dtype=np.int64)

    NEIGHBOURHOODS.register(AliasedNeighbourhood, "test_alias")
    try:
        loaded = _save_with_neighbourhood(tmp_path, AliasedNeighbourhood())
    finally:
        NEIGHBOURHOODS._items.pop("test_alias")

    assert isinstance(loaded.geometry.neighbourhood, AliasedNeighbourhood)


def test_an_unknown_neighbourhood_name_loads_as_moore_with_a_warning(tmp_path):
    import json

    from cellular_automata.neighbourhoods.MooreNeighbourhood import MooreNeighbourhood

    metadata = {"geometry_size": [2, 2, 2], "geometry_neighbourhood": "Gone"}
    np.savez_compressed(
        tmp_path / "gone.npz",
        __state_tracker_metadata__=np.array(json.dumps(metadata)),
        alive=np.zeros((1, 2, 2, 2), dtype=np.uint8),
    )

    with pytest.warns(UserWarning, match="Gone"):
        loaded = StateTracker.load(str(tmp_path / "gone.npz"))

    assert type(loaded.geometry.neighbourhood) is MooreNeighbourhood


@pytest.mark.parametrize("stride", [0, -1])
def test_playback_stride_must_be_positive(stride):
    tracker = _tracker_with_steps([0, 5])

    with pytest.raises(ValueError, match="stride"):
        TrackedStatePlayback(tracker, stride=stride)


@pytest.mark.parametrize("step", [-1, 0])
def test_an_empty_tracker_says_it_has_no_frames(step):
    with pytest.raises(ValueError, match="no recorded frames"):
        StateTracker(["alive"]).frame(step)


def test_a_real_run_with_record_every_is_looked_up_by_step():
    tracker = StateTracker(["alive"], record_every=5)
    sim = _gol_sim(tracker, max_steps=12)
    while sim.step() == 0:
        pass

    assert tracker.steps == [0, 5, 10, 12]
    np.testing.assert_array_equal(tracker.to_state(12)["alive"], sim.state["alive"])
    with pytest.raises(ValueError, match="step 6 was not recorded"):
        tracker.to_state(6)
