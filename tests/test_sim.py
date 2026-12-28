import numpy as np
import pytest

from cellular_automata.Geometry import Geometry
from cellular_automata.Rule import Rule, StepContext
from cellular_automata.rules.BacteriaGrowth import BacteriaGrowth
from cellular_automata.rules.GameOfLife3D import GameOfLife3D
from cellular_automata.rules.Utilization import Utilization
from cellular_automata.Sim import CellularAutomaton
from cellular_automata.State import State


def test_cellular_automaton_initialisation():
    geometry = Geometry((3, 3, 3), axes="xyz", periodicity="")
    gol = GameOfLife3D(geometry=geometry, time_step=1000)
    ca = CellularAutomaton(geometry=geometry, rules=[gol])

    assert ca.rules == [gol]
    assert ca.step_no == 0

    # checks for correctness of aggregated rules
    assert "alive" in ca.state.keys


def test_step_incrementation():
    geometry = Geometry((3, 3, 3), axes="xyz", periodicity="")
    gol = GameOfLife3D(geometry=geometry, time_step=1000)
    ca = CellularAutomaton(geometry=geometry, rules=[gol])

    assert ca.step_no == 0
    ca.step()
    assert ca.step_no == 1


def test_gol_correctness():
    size = (1, 5, 5)
    g = Geometry(size=size, axes="xyz", periodicity="")
    ca = CellularAutomaton(g, [GameOfLife3D(g, time_step=1, eb=2, eh=3, fb=3, fh=3)])

    def gol_state_from_array(array: np.ndarray):
        return array

    def array_from_gol_state(state_data):
        arr = state_data["alive"]
        return arr

    # blinker test
    even_state = np.array(
        [
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        ],
        dtype=np.uint8,
    )
    odd_state = np.array(
        [
            [
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        ],
        dtype=np.uint8,
    )

    ca.state["alive"] = gol_state_from_array(even_state)

    # should see periodic behavior
    ca.step()
    ca_state_arr = array_from_gol_state(ca.state)
    assert np.array_equal(ca_state_arr, odd_state)

    ca.step()
    ca_state_arr = array_from_gol_state(ca.state)
    assert np.array_equal(ca_state_arr, even_state)

    # test 2
    states = [
        np.array(
            [
                [
                    [1, 0, 0, 1, 0],
                    [0, 1, 1, 0, 1],
                    [0, 0, 1, 0, 0],
                    [0, 1, 1, 0, 1],
                    [0, 0, 0, 1, 0],
                ]
            ],
            dtype=np.uint8,
        ),
        np.array(
            [
                [
                    [0, 1, 1, 1, 0],
                    [0, 1, 1, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 1, 1, 0, 0],
                    [0, 0, 1, 1, 0],
                ]
            ],
            dtype=np.uint8,
        ),
        np.array(
            [
                [
                    [0, 1, 0, 1, 0],
                    [0, 1, 0, 1, 0],
                    [0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0],
                    [0, 1, 1, 1, 0],
                ]
            ],
            dtype=np.uint8,
        ),
        np.array(
            [
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 1, 0, 1, 0],
                    [0, 1, 0, 1, 0],
                    [0, 1, 0, 1, 0],
                ]
            ],
            dtype=np.uint8,
        ),
        np.array(
            [
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [1, 1, 0, 1, 1],
                    [0, 0, 0, 0, 0],
                ]
            ],
            dtype=np.uint8,
        ),
        np.zeros(shape=(1, 5, 5), dtype=np.uint8),
    ]

    ca.state["alive"] = gol_state_from_array(states[0])

    for i in range(1, len(states)):
        ca.step()
        ca_state_arr = array_from_gol_state(ca.state)
        assert np.array_equal(ca_state_arr, states[i])


def _utilization_sim(key_layers):
    geometry = Geometry((3, 3, 3), axes="xyz", periodicity="")
    rule = Utilization(
        geometry=geometry,
        time_step=1000,
        bacteria_keys=["alive"],
        substrate_key="substrate",
    )
    ca = CellularAutomaton(geometry=geometry, rules=[rule], state=None)
    ca.state = State(geometry, random=None, cell_keys=["alive", "substrate"], key_layers=key_layers)
    return ca


class _ZeroRandom:
    """Generator whose random() always returns 0, so every probability check passes."""

    def __init__(self):
        self._rng = np.random.default_rng(0)

    def random(self, size=None):
        return 0.0 if size is None else np.zeros(size)

    def __getattr__(self, name):
        return getattr(self._rng, name)


def test_utilization_consumes_only_one_substrate_particle_per_cell():
    ca = _utilization_sim(key_layers=[1, 6])
    ca.state["alive"][1, 1, 1] = 1
    ca.state["substrate"][1, 1, 2] = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
    ca.rules[0].rng = _ZeroRandom()

    ca.step()

    assert int(np.sum(ca.state["substrate"])) == 1
    assert int(np.sum(ca.state["alive"])) == 1


def test_bacteria_growth_claims_each_target_cell_once():
    geometry = Geometry((3, 3, 3), axes="xyz", periodicity="")
    rule = BacteriaGrowth(
        geometry=geometry, bacteria_keys=["alive"], substrate_key="substrate", time_step=1000
    )
    ca = CellularAutomaton(geometry=geometry, rules=[rule], state=None)
    ca.state = State(geometry, random=None, cell_keys=["alive", "substrate"], key_layers=[1, 1])

    ca.state["alive"][...] = np.ones((3, 3, 3), dtype=np.uint8)
    ca.state["alive"][1, 1, 1] = 0

    ca.state["substrate"][...] = np.zeros((3, 3, 3), dtype=np.uint8)
    ca.state["substrate"][1, 1, 1] = 1

    ca.rules[0].rng = _ZeroRandom()

    ca.step()

    assert ca.state["alive"][1, 1, 1] == 1
    assert int(np.sum(ca.state["alive"])) == 27


if __name__ == "__main__":
    test_gol_correctness()


class _CountingRule(Rule):
    def __init__(self, geometry, time_step):
        super().__init__(geometry, time_step)
        self.calls = 0

    def apply_state(self, state, ctx=None):
        self.calls += 1
        return state


def _geometry():
    return Geometry((2, 2, 2), axes="xyz", periodicity="")


def test_rules_run_max_dt_over_dt_times_per_step():
    g = _geometry()
    slow, fast = _CountingRule(g, time_step=10), _CountingRule(g, time_step=2)
    ca = CellularAutomaton(g, [slow, fast], state=State(g, cell_keys=["x"]))

    ca.step()

    assert (slow.calls, fast.calls) == (1, 5)


class _RecordingRule(Rule):
    def __init__(self, geometry, time_step, name, log):
        super().__init__(geometry, time_step)
        self.name, self.log = name, log

    def apply_state(self, state, ctx=None):
        self.log.append(self.name)
        return state


@pytest.mark.parametrize(
    ("dts", "expected"),
    [
        # slow listed first: one round-robin pass runs slow once, then fast finishes alone
        ((5, 1), ["slow", "fast", "fast", "fast", "fast", "fast"]),
        # fast listed first: the passes interleave, so slow runs second, not last
        ((1, 5), ["fast", "slow", "fast", "fast", "fast", "fast"]),
    ],
)
def test_step_runs_rules_round_robin_in_list_order(dts, expected):
    """Each pass over the rule list runs every rule with runs left once, in list order.

    A scheduler that ran each rule's runs as one block would give
    [fast x5, slow] for the second case and fail here.
    """
    g = _geometry()
    log: list[str] = []
    names = ["slow" if dt == max(dts) else "fast" for dt in dts]
    rules = [_RecordingRule(g, dt, name, log) for dt, name in zip(dts, names, strict=True)]
    ca = CellularAutomaton(g, rules, state=State(g, cell_keys=["x"]), seed=0)

    ca.step()

    assert log == expected


def test_warns_when_rule_runs_are_capped():
    g = _geometry()
    with pytest.warns(UserWarning, match="capped"):
        CellularAutomaton(
            g,
            [_CountingRule(g, time_step=1000), _CountingRule(g, time_step=1)],
            state=State(g, cell_keys=["x"]),
        )


def test_warns_when_time_steps_do_not_divide_evenly():
    g = _geometry()
    with pytest.warns(UserWarning, match="not a whole multiple"):
        CellularAutomaton(
            g,
            [_CountingRule(g, time_step=10), _CountingRule(g, time_step=3)],
            state=State(g, cell_keys=["x"]),
        )


def test_no_warning_for_compatible_time_steps(recwarn):
    g = _geometry()
    CellularAutomaton(
        g,
        [_CountingRule(g, time_step=10), _CountingRule(g, time_step=0.1)],
        state=State(g, cell_keys=["x"]),
    )

    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_float_time_step_ratio_is_not_floored_down():
    # 10 // 0.1 == 99.0 in floating point
    g = _geometry()
    slow, fast = _CountingRule(g, time_step=10), _CountingRule(g, time_step=0.1)
    ca = CellularAutomaton(g, [slow, fast], state=State(g, cell_keys=["x"]))

    ca.step()

    assert fast.calls == 100


class _ContextRule(Rule):
    def __init__(self, geometry, time_step):
        super().__init__(geometry, time_step)
        self.contexts = []

    def apply_state(self, state, ctx=None):
        self.contexts.append(ctx)
        return state


def test_rules_get_the_step_context_instead_of_a_state_back_reference():
    g = _geometry()
    rule = _ContextRule(g, time_step=1)
    ca = CellularAutomaton(g, [rule], state=State(g, cell_keys=["x"]), max_steps=5)

    ca.step()
    ca.step()

    assert rule.contexts == [StepContext(0, 5), StepContext(1, 5)]
    assert not hasattr(ca.state, "sim")


def test_state_for_another_grid_size_is_rejected():
    # a 2x2x2 state used to be accepted by a 4x4x4 simulation
    g = Geometry((4, 4, 4), axes="xyz", periodicity="")
    small = Geometry((2, 2, 2), axes="xyz", periodicity="")

    with pytest.raises(ValueError, match=r"state grid \(2, 2, 2\).*\(4, 4, 4\)"):
        CellularAutomaton(g, [_CountingRule(g, time_step=1)], state=State(small, cell_keys=["x"]))


def test_rule_for_another_grid_size_is_rejected():
    g = Geometry((4, 4, 4), axes="xyz", periodicity="")
    small = Geometry((2, 2, 2), axes="xyz", periodicity="")

    with pytest.raises(ValueError, match=r"_CountingRule.*\(2, 2, 2\).*\(4, 4, 4\)"):
        CellularAutomaton(
            g,
            [_CountingRule(g, time_step=1), _CountingRule(small, time_step=1)],
            state=State(g, cell_keys=["x"]),
        )


def test_rule_for_another_grid_size_is_rejected_without_a_state():
    g = Geometry((4, 4, 4), axes="xyz", periodicity="")
    small = Geometry((2, 2, 2), axes="xyz", periodicity="")

    with pytest.raises(ValueError, match=r"_CountingRule.*\(2, 2, 2\)"):
        CellularAutomaton(g, [_CountingRule(small, time_step=1)])


def test_equal_geometries_of_the_same_size_are_accepted():
    g = Geometry((2, 2, 2), axes="xyz", periodicity="")
    other = Geometry((2, 2, 2), axes="xyz", periodicity="")

    ca = CellularAutomaton(
        g, [_CountingRule(other, time_step=1)], state=State(other, cell_keys=["x"])
    )

    assert ca.state.shape == (2, 2, 2)


# --- the run cap is a model setting (D10, #87) --------------------------------


def _capped(**kwargs):
    g = _geometry()
    return CellularAutomaton(
        g,
        [_CountingRule(g, time_step=1000), _CountingRule(g, time_step=1)],
        state=State(g, cell_keys=["x"]),
        seed=0,
        **kwargs,
    )


def test_default_cap_warning_says_how_to_make_it_explicit():
    with pytest.warns(UserWarning, match="set sim.max_runs_per_step"):
        ca = _capped()
    assert ca.rule_exec_n_times == [1, 500]


def test_explicit_cap_is_used_without_a_warning(recwarn):
    ca = _capped(max_runs_per_step=40)

    assert ca.rule_exec_n_times == [1, 40]
    assert not [w for w in recwarn if "capped" in str(w.message)]


def test_explicit_cap_above_the_ratio_runs_every_time():
    assert _capped(max_runs_per_step=5000).rule_exec_n_times == [1, 1000]


@pytest.mark.parametrize("cap", [0, -1, 2.5, True, "500"])
def test_cap_must_be_a_whole_number_of_at_least_one(cap):
    with pytest.raises(ValueError, match="max_runs_per_step"):
        _capped(max_runs_per_step=cap)
