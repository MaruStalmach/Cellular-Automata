"""Configs can extend a base config (decision D5, #90)."""

import json
from pathlib import Path
from typing import Any

import pytest

from cellular_automata.config.Parser import load_config, parse_json


def _write(directory: Path, name: str, data: dict) -> Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


BASE: dict[str, Any] = {
    "sim": {"size": [4, 4, 4], "periodicity": "", "max_steps": 1, "render": False, "seed": 1},
    "state_keys": [{"name": "alive"}, {"name": "dead", "dtype": "np.uint8"}],
    "rules": [
        {"name": "GameOfLife3D", "args": {"time_step": 1, "eb": 2, "eh": 3}},
        {"name": "BacteriaDecay", "args": {"time_step": 1, "target_keys": ["dead"]}},
    ],
}


def test_a_config_without_extends_loads_as_is(tmp_path: Path):
    assert load_config(_write(tmp_path, "plain.json", BASE)) == BASE


def test_objects_merge_and_keep_the_base_key_order(tmp_path: Path):
    _write(tmp_path, "base.json", BASE)
    child = _write(tmp_path, "child.json", {"extends": "base.json", "sim": {"max_steps": 9}})

    config = load_config(child)

    assert "extends" not in config
    assert config["sim"] == {**BASE["sim"], "max_steps": 9}
    assert list(config["sim"]) == list(BASE["sim"])
    assert list(config) == list(BASE)


def test_rules_and_state_keys_merge_by_name(tmp_path: Path):
    _write(tmp_path, "base.json", BASE)
    child = _write(
        tmp_path,
        "child.json",
        {
            "extends": "base.json",
            "rules": [
                {"name": "GameOfLife3D", "args": {"eh": 4}},
                {"name": "Diffusion", "args": {"time_step": 1}},
            ],
            "state_keys": [{"name": "dead", "dtype": "np.int16"}],
        },
    )

    config = load_config(child)

    assert [rule["name"] for rule in config["rules"]] == [
        "GameOfLife3D",
        "BacteriaDecay",
        "Diffusion",
    ], "matched entries stay in place, new ones go at the end"
    assert config["rules"][0]["args"] == {"time_step": 1, "eb": 2, "eh": 4}
    assert config["state_keys"] == [{"name": "alive"}, {"name": "dead", "dtype": "np.int16"}]


def test_other_lists_and_values_replace_the_base(tmp_path: Path):
    _write(tmp_path, "base.json", BASE)
    child = _write(tmp_path, "child.json", {"extends": "base.json", "sim": {"size": [3, 3, 3]}})

    assert load_config(child)["sim"]["size"] == [3, 3, 3]


def test_extends_is_relative_to_the_config_and_can_chain(tmp_path: Path):
    _write(tmp_path, "shared/base.json", BASE)
    _write(tmp_path, "shared/middle.json", {"extends": "base.json", "sim": {"max_steps": 5}})
    child = _write(
        tmp_path, "study/child.json", {"extends": "../shared/middle.json", "sim": {"seed": 7}}
    )

    sim = load_config(child)["sim"]

    assert (sim["max_steps"], sim["seed"]) == (5, 7)


def test_parse_json_builds_an_extending_config(tmp_path: Path):
    _write(tmp_path, "base.json", BASE)
    child = _write(tmp_path, "child.json", {"extends": "base.json", "sim": {"size": [3, 3, 3]}})

    ca_sim, renderer = parse_json(child)

    assert ca_sim.geometry.size == (3, 3, 3) and renderer is None


def test_a_cycle_is_an_error(tmp_path: Path):
    _write(tmp_path, "a.json", {"extends": "b.json"})
    _write(tmp_path, "b.json", {"extends": "a.json"})

    with pytest.raises(ValueError, match="extends itself: a.json -> b.json -> a.json"):
        load_config(tmp_path / "a.json")


def test_a_missing_base_is_an_error(tmp_path: Path):
    child = _write(tmp_path, "child.json", {"extends": "nowhere.json"})

    with pytest.raises(FileNotFoundError, match="nowhere.json"):
        load_config(child)


@pytest.mark.parametrize(
    "base_rules, child_rules, match",
    [
        (BASE["rules"], [{"args": {}}], "needs a name"),
        (BASE["rules"] * 2, [{"name": "BacteriaDecay"}], "2 entries named 'BacteriaDecay'"),
    ],
)
def test_named_entries_must_be_unambiguous(tmp_path: Path, base_rules, child_rules, match):
    _write(tmp_path, "base.json", {**BASE, "rules": base_rules})
    child = _write(tmp_path, "child.json", {"extends": "base.json", "rules": child_rules})

    with pytest.raises(ValueError, match=match):
        load_config(child)
