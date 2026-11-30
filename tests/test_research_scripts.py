"""Research scripts pass a seed into the configs they generate (REPRO-1)."""

import importlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "research" / "bioreactor" / "scripts"


def _screening(monkeypatch, tmp_path: Path):
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    sys.modules.pop("screening", None)
    screening = importlib.import_module("screening")
    configs = tmp_path / "configs"
    configs.mkdir(exist_ok=True)
    shutil.copy(REPO_ROOT / "research/bioreactor/configs/screen.json", configs)
    monkeypatch.setattr(screening, "STUDY_DIR", tmp_path)
    return screening


def test_screening_config_records_the_given_seed(monkeypatch, tmp_path: Path):
    screening = _screening(monkeypatch, tmp_path)

    path = screening.save_screening_config({}, run_no=1, seed=123)

    assert json.loads(path.read_text())["sim"]["seed"] == 123


class _StopTrial(Exception):
    pass


def test_bayesian_optimization_seeds_every_trial_through_the_config(monkeypatch, tmp_path):
    _screening(monkeypatch, tmp_path)
    sys.modules.pop("bayesian_optimization", None)
    bo = importlib.import_module("bayesian_optimization")
    calls = []

    def record_config(*args, **kwargs):
        calls.append(kwargs)
        return tmp_path / "unused.json"

    def stop(_path):
        raise _StopTrial

    monkeypatch.setattr(bo, "save_screening_config", record_config)
    monkeypatch.setattr(bo, "parse_json", stop)
    monkeypatch.setattr(bo, "interactions_from_vector", lambda base, values: {})

    def no_global_seed(_seed):
        raise AssertionError("rules draw from self.rng; seed through sim.seed instead")

    monkeypatch.setattr(bo.np.random, "seed", no_global_seed)

    for run_no in (1, 2):
        try:
            bo.run_trial(run_no, values=None, base_interactions={}, real_data=None, method="ei")
        except _StopTrial:
            pass

    assert [call.get("seed") for call in calls] == [bo.RANDOM_SEED, bo.RANDOM_SEED]


# --- calc_rmse maps measurement times to frames through the step length (RES-2) ---


def _old_calc_rmse(screening, relative_sim, relative_data):
    """calc_rmse before RES-2: assumed 1 step = 30 min and one frame per step."""
    time_idx = np.asarray(relative_data["time"].values * 2, dtype=int)
    sim = relative_sim[:, time_idx]
    total = 0.0
    for i in range(len(relative_data)):
        errors = []
        for j, name in enumerate(screening.BACTERIA_KEYS):
            name = "Rest" if name == "Other_bacteria" else name
            errors.append((relative_data.iloc[i][name] - sim[j, i]) ** 2)
        total += np.mean(errors)
    return float(np.sqrt(total / len(relative_data)))


def _random_sim(screening, n_frames, seed=0):
    sim = np.random.default_rng(seed).random((len(screening.BACTERIA_KEYS), n_frames))
    return sim / sim.sum(axis=0)


def test_calc_rmse_matches_the_old_result_at_30_minute_steps(monkeypatch, tmp_path):
    screening = _screening(monkeypatch, tmp_path)
    monkeypatch.setattr(screening, "STUDY_DIR", REPO_ROOT / "research" / "bioreactor")
    data = screening.get_real_data()
    sim = _random_sim(screening, n_frames=1249)

    new = screening.calc_rmse(sim, data, step_seconds=1800)

    assert new == pytest.approx(_old_calc_rmse(screening, sim, data), rel=1e-12)


def test_calc_rmse_follows_the_step_length_and_recorded_steps(monkeypatch, tmp_path):
    screening = _screening(monkeypatch, tmp_path)
    data = pd.DataFrame({key: [0.5, 0.25] for key in screening.DATA_COLUMNS.values()})
    data["time"] = [1.0, 2.0]  # hours
    sim = _random_sim(screening, n_frames=5)

    # 30-minute steps, every second one recorded: frames are steps 0, 2, 4, 6, 8,
    # so hour 1 (step 2) is frame 1 and hour 2 (step 4) is frame 2
    every_other = screening.calc_rmse(sim, data, step_seconds=1800, recorded_steps=[0, 2, 4, 6, 8])
    # one-hour steps, all recorded: hour 1 is frame 1 and hour 2 is frame 2 as well
    hourly = screening.calc_rmse(sim, data, step_seconds=3600)
    # 30-minute steps, all recorded: hours 1 and 2 are frames 2 and 4
    half_hourly = screening.calc_rmse(sim, data, step_seconds=1800)

    assert every_other == pytest.approx(hourly)
    assert half_hourly == pytest.approx(screening.calc_rmse(sim[:, [0, 2, 4]], data, 3600))


def test_calc_rmse_rejects_a_run_shorter_than_the_data(monkeypatch, tmp_path):
    screening = _screening(monkeypatch, tmp_path)
    data = pd.DataFrame({key: [1.0] for key in screening.DATA_COLUMNS.values()})
    data["time"] = [10.0]

    with pytest.raises(ValueError, match=r"no recorded frame for steps \[20\]"):
        screening.calc_rmse(_random_sim(screening, n_frames=5), data, step_seconds=1800)


def test_calc_rmse_rejects_times_between_steps(monkeypatch, tmp_path):
    screening = _screening(monkeypatch, tmp_path)
    data = pd.DataFrame({key: [1.0] for key in screening.DATA_COLUMNS.values()})
    data["time"] = [0.25]

    with pytest.raises(ValueError, match="not whole steps"):
        screening.calc_rmse(_random_sim(screening, n_frames=5), data, step_seconds=1800)


# --- shared helpers (RES-2) ----------------------------------------------------------


def _common(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    sys.modules.pop("bioreactor_common", None)
    return importlib.import_module("bioreactor_common")


def test_load_interactions_reads_the_species_interaction_rule(monkeypatch):
    common = _common(monkeypatch)
    config = json.loads((REPO_ROOT / "research/bioreactor/configs/screen.json").read_text())
    (expected,) = [
        r["args"]["interactions"] for r in config["rules"] if r["name"] == "SpeciesInteraction"
    ]

    assert common.load_interactions("screen") == expected


def test_load_interactions_without_the_rule_raises(monkeypatch, tmp_path):
    common = _common(monkeypatch)
    (tmp_path / "plain.json").write_text(json.dumps({"rules": [{"name": "Diffusion", "args": {}}]}))

    with pytest.raises(ValueError, match="SpeciesInteraction rule was not found"):
        common.load_interactions("plain", configs_dir=tmp_path)


def test_scripts_share_one_study_dir(monkeypatch, tmp_path):
    common = _common(monkeypatch)
    screening = _screening(monkeypatch, tmp_path)
    sys.modules.pop("analyze_screening", None)
    analyze = importlib.import_module("analyze_screening")

    assert common.STUDY_DIR == REPO_ROOT / "research" / "bioreactor"
    assert analyze.RESULTS_DIR == common.STUDY_DIR / "results"
    assert screening.CONFIGS_DIR == common.CONFIGS_DIR


# --- command-line options (RES-2) ------------------------------------------------------


def _bo(monkeypatch, tmp_path):
    _screening(monkeypatch, tmp_path)
    sys.modules.pop("bayesian_optimization", None)
    return importlib.import_module("bayesian_optimization")


def test_option_defaults_are_the_previous_constants(monkeypatch, tmp_path):
    bo = _bo(monkeypatch, tmp_path)
    screening = sys.modules["screening"]

    s = screening.parse_args([])
    b = bo.parse_args([])

    assert (s.runs, s.bio_number, s.config, s.active_pairs, s.value_scale, s.seed) == (
        12,
        4,
        "screen",
        18,
        0.8,
        None,
    )
    assert (b.bio_number, b.config, b.initial_runs, b.bo_runs, b.seed, b.seeds, b.radius) == (
        4,
        "bo",
        5,
        10,
        bo.RANDOM_SEED,
        1,
        0.5,
    )


def test_bo_rejects_zero_seeds(monkeypatch, tmp_path):
    bo = _bo(monkeypatch, tmp_path)

    with pytest.raises(SystemExit):
        bo.parse_args(["--seeds", "0"])


def test_bo_trial_scores_the_mean_over_its_seeds(monkeypatch, tmp_path):
    from types import SimpleNamespace

    bo = _bo(monkeypatch, tmp_path)
    used_seeds = []
    rmse_by_seed = {7: 0.2, 8: 0.4, 9: 0.6}

    def save_config(interactions, run_no, config_name, seed, run_dir=""):
        used_seeds.append(seed)
        return bo.CONFIGS_DIR / f"{config_name}_{run_no}.json"

    monkeypatch.setattr(bo, "save_screening_config", save_config)
    monkeypatch.setattr(bo, "interactions_from_vector", lambda base, values: {})
    monkeypatch.setattr(
        bo,
        "parse_json",
        lambda path: (SimpleNamespace(max_dt=1800, tracker=SimpleNamespace(steps=None)), None),
    )
    monkeypatch.setattr(bo, "get_relative_sim_data", lambda sim: None)
    monkeypatch.setattr(bo, "calc_rmse", lambda *args: rmse_by_seed[used_seeds[-1]])
    results = tmp_path / "bo.csv"

    score = bo.run_trial(
        3,
        np.zeros(len(bo.SELECTED_PAIRS)),
        {},
        None,
        seeds=(7, 8, 9),
        results_path=results,
        method="ei",
    )

    assert used_seeds == [7, 8, 9]
    assert score == pytest.approx(0.4)
    row = pd.read_csv(results).iloc[0]
    assert (row["run_no"], row["seeds"]) == (3, 3)
    assert row["rmse_sd"] == pytest.approx(0.2)


def test_screening_main_passes_its_options_through(monkeypatch, tmp_path):
    screening = _screening(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(screening, "get_real_data", lambda bio_number: f"bio{bio_number}")
    monkeypatch.setattr(screening, "load_interactions", lambda name: {"from": name})

    def trial(run_no, data, base, **kwargs):
        calls.append((run_no, data, base, kwargs))
        return {"run_no": run_no, "seed": 0, "rmse": 0.1, "active_pairs": [], "config_path": "x"}

    monkeypatch.setattr(screening, "run_screening_trial", trial)
    output = tmp_path / "out.csv"

    screening.main(
        [
            "--runs",
            "2",
            "--bio-number",
            "3",
            "--config",
            "bo",
            "--active-pairs",
            "5",
            "--value-scale",
            "0.3",
            "--seed",
            "1",
            "--output",
            str(output),
        ]
    )

    assert [c[0] for c in calls] == [0, 1]
    _, data, base, kwargs = calls[0]
    assert (data, base) == ("bio3", {"from": "bo"})
    assert (kwargs["config_name"], kwargs["active_pairs"], kwargs["value_scale"]) == ("bo", 5, 0.3)
    assert len(pd.read_csv(output)) == 2


# --- the BO surrogate, initial points, configs and resume (RES-5) ----------------------


def _toy_observations(count=15, dims=10, seed=0):
    """Sobol points in the unit cube, scored like RMSEs (0.20-0.25) by a bowl.

    The bowl's minimum is the centre of the cube, so every corner is far from it.
    """
    from scipy.stats import qmc

    points = qmc.Sobol(d=dims, scramble=True, seed=seed).random(count)
    distance = np.sum((points - 0.5) ** 2, axis=1)
    scores = 0.20 + 0.05 * (distance - distance.min()) / (distance.max() - distance.min())
    return points, scores


def _corners(dims=10):
    return np.array(np.meshgrid(*[[0.0, 1.0]] * dims)).reshape(dims, -1).T


# design 8 is one where a length scale of 0.05 would turn the GP into white noise
@pytest.mark.parametrize("design", [0, 1, 2, 8])
def test_expected_improvement_is_highest_near_the_best_point(monkeypatch, tmp_path, design):
    bo = _bo(monkeypatch, tmp_path)
    points, scores = _toy_observations(seed=design)
    best = points[np.argmin(scores)]
    steps = np.random.default_rng(1).normal(size=(200, points.shape[1]))
    near = np.clip(best + 0.2 * steps / np.linalg.norm(steps, axis=1)[:, None], 0, 1)

    near_ei = bo.expected_improvement(near, points, scores)
    corner_ei = bo.expected_improvement(_corners(), points, scores)

    assert near_ei.max() > 1.5 * corner_ei.max()


def _fixed_gp(monkeypatch, bo, length_scale, noise):
    monkeypatch.setattr(bo, "LENGTH_SCALES", np.array([length_scale]))
    monkeypatch.setattr(bo, "NOISE_VARIANCES", np.array([noise]))


def test_expected_improvement_far_from_the_data_is_the_prior_value(monkeypatch, tmp_path):
    bo = _bo(monkeypatch, tmp_path)
    _fixed_gp(monkeypatch, bo, length_scale=0.1, noise=1e-6)
    # far away the posterior is the prior: mean 0.25 and sd 0.05 (the scores' mean and
    # sd), so z = (0.2 - 0.25) / 0.05 = -1 and EI = 0.05 * (phi(1) - (1 - Phi(1)))
    expected = 0.05 * (0.24197072451914337 - 0.15865525393145707)

    ei = bo.expected_improvement(
        np.array([[100.0]]), np.array([[0.0], [1.0]]), np.array([0.2, 0.3])
    )

    assert ei[0] == pytest.approx(expected, rel=1e-9)


def test_expected_improvement_between_two_points_matches_monte_carlo(monkeypatch, tmp_path):
    bo = _bo(monkeypatch, tmp_path)
    _fixed_gp(monkeypatch, bo, length_scale=0.5, noise=0.01)
    observations, scores = np.array([[0.0], [1.0]]), np.array([0.2, 0.3])
    candidate = np.array([[-0.4]])
    # the posterior written out with an explicit inverse, on standardised scores
    standardised = (scores - 0.25) / 0.05
    inverse = np.linalg.inv(np.exp(-0.5 * np.array([[0, 1], [1, 0]]) / 0.25) + 0.01 * np.eye(2))
    cross = np.exp(-0.5 * (candidate[0, 0] - observations[:, 0]) ** 2 / 0.25)
    mean = 0.25 + 0.05 * cross @ inverse @ standardised
    sd = 0.05 * np.sqrt(1 - cross @ inverse @ cross)
    draws = np.random.default_rng(5).normal(mean, sd, size=2_000_000)

    ei = bo.expected_improvement(candidate, observations, scores)

    assert ei[0] == pytest.approx(np.mean(np.maximum(0.2 - draws, 0)), rel=1e-2)


def test_expected_improvement_is_zero_at_an_observed_point(monkeypatch, tmp_path):
    bo = _bo(monkeypatch, tmp_path)
    _fixed_gp(monkeypatch, bo, length_scale=0.5, noise=1e-8)
    observations, scores = np.array([[0.0], [1.0]]), np.array([0.2, 0.3])

    ei = bo.expected_improvement(observations, observations, scores)

    assert ei == pytest.approx([0.0, 0.0], abs=1e-5)  # vs 0.004 far from the data


def test_expected_improvement_does_not_depend_on_the_score_units(monkeypatch, tmp_path):
    bo = _bo(monkeypatch, tmp_path)
    points, scores = _toy_observations()
    candidates = np.random.default_rng(2).random((500, points.shape[1]))

    ei = bo.expected_improvement(candidates, points, scores)
    scaled = bo.expected_improvement(candidates, points, 1000 * scores - 50)

    np.testing.assert_allclose(scaled, 1000 * ei, rtol=1e-6, atol=1e-9)


def test_gp_fits_the_noise_in_the_scores(monkeypatch, tmp_path):
    bo = _bo(monkeypatch, tmp_path)
    points, smooth = _toy_observations(count=64, dims=2)
    smooth = (smooth - smooth.mean()) / smooth.std()
    # noise sd 0.3 on a unit-variance function: about 0.08 of the standardised variance
    noisy = smooth + np.random.default_rng(3).normal(scale=0.3, size=len(points))

    assert bo.fit_gp(points, smooth).noise < 1e-3
    assert 0.02 < bo.fit_gp(points, noisy).noise < 0.3


def test_gp_fits_a_shorter_length_scale_to_a_wigglier_function(monkeypatch, tmp_path):
    bo = _bo(monkeypatch, tmp_path)
    points, _ = _toy_observations(count=64, dims=2)

    def wave(frequency):
        return np.sin(frequency * np.pi * points[:, 0]) * np.cos(frequency * np.pi * points[:, 1])

    assert bo.fit_gp(points, wave(1)).length_scale > 1.5 * bo.fit_gp(points, wave(2)).length_scale


def test_propose_does_not_depend_on_the_size_of_the_search_box(monkeypatch, tmp_path):
    bo = _bo(monkeypatch, tmp_path)
    points, scores = _toy_observations()
    proposals = []
    for lower, upper in ((np.full(10, -0.2), np.full(10, 0.3)), (np.zeros(10), np.full(10, 0.01))):
        proposed = bo.propose(
            lower + points * (upper - lower), scores, lower, upper, np.random.default_rng(4)
        )
        assert np.all((lower <= proposed) & (proposed <= upper))
        proposals.append((proposed - lower) / (upper - lower))

    np.testing.assert_allclose(proposals[0], proposals[1])


class _Interrupted(Exception):
    pass


def _fake_bo_main(monkeypatch, tmp_path, fail_after=None):
    """bo.main without simulations: each trial records its point and scores it by a bowl.

    The base config is a copy of configs/bo.json in tmp_path, so tests can edit it.
    """
    bo = _bo(monkeypatch, tmp_path)
    configs = tmp_path / "configs"
    shutil.copy(REPO_ROOT / "research/bioreactor/configs/bo.json", configs)
    monkeypatch.setattr(bo, "CONFIGS_DIR", configs)
    common = sys.modules["bioreactor_common"]
    monkeypatch.setattr(
        bo, "load_interactions", lambda name: common.load_interactions(name, configs_dir=configs)
    )
    monkeypatch.setattr(bo, "get_real_data", lambda bio_number: None)
    points = []

    def trial(run_no, values, base, real_data, seeds, config_name, results_path, method):
        if fail_after is not None and len(points) >= fail_after:
            raise _Interrupted
        points.append(np.asarray(values, dtype=float))
        score = 0.2 + float(np.sum((np.asarray(values) - 0.1) ** 2))
        bo.save_result(run_no, values, score, "x.json", path=results_path, method=method)
        return score

    monkeypatch.setattr(bo, "run_trial", trial)
    return bo, points


def _sobol_points(bo, seed, count):
    from scipy.stats import qmc

    baseline = bo.vector_from_interactions(bo.load_interactions("bo"))
    lower = np.maximum(bo.VALUE_BOUNDS[0], baseline - bo.VALUE_RADIUS)
    upper = np.minimum(bo.VALUE_BOUNDS[1], baseline + bo.VALUE_RADIUS)
    sobol = qmc.Sobol(d=len(bo.SELECTED_PAIRS), scramble=True, seed=seed).random(count)
    return baseline, qmc.scale(sobol, lower, upper)


def test_initial_points_are_one_sobol_sequence_also_after_resuming(monkeypatch, tmp_path):
    results = tmp_path / "bo.csv"
    options = ["--results", str(results), "--initial-runs", "4", "--bo-runs", "0", "--seed", "5"]
    bo, first = _fake_bo_main(monkeypatch, tmp_path, fail_after=3)
    with pytest.raises(_Interrupted):
        bo.main(options)
    bo, rest = _fake_bo_main(monkeypatch, tmp_path)
    bo.main(options)

    baseline, sobol = _sobol_points(bo, seed=5, count=4)
    np.testing.assert_allclose(np.array(first + rest), np.array([baseline, *sobol]))
    assert list(pd.read_csv(results)["method"]) == ["baseline"] + ["sobol"] * 4


def test_more_initial_runs_on_resume_continue_the_sobol_sequence(monkeypatch, tmp_path):
    results = tmp_path / "bo.csv"
    options = ["--results", str(results), "--bo-runs", "2", "--seed", "5"]
    bo, first = _fake_bo_main(monkeypatch, tmp_path)
    bo.main([*options, "--initial-runs", "2"])
    bo, rest = _fake_bo_main(monkeypatch, tmp_path)

    bo.main([*options, "--initial-runs", "4"])

    _, sobol = _sobol_points(bo, seed=5, count=4)
    np.testing.assert_allclose(np.array(first[1:3]), sobol[:2])
    np.testing.assert_allclose(np.array(rest), sobol[2:])
    methods = list(pd.read_csv(results)["method"])
    assert methods == ["baseline", "sobol", "sobol", "ei", "ei", "sobol", "sobol"]


def test_a_resumed_run_proposes_the_points_of_an_uninterrupted_one(monkeypatch, tmp_path):
    options = ["--initial-runs", "2", "--bo-runs", "3"]
    whole_dir, split_dir = tmp_path / "whole", tmp_path / "split"
    whole_dir.mkdir()
    split_dir.mkdir()
    bo, whole = _fake_bo_main(monkeypatch, whole_dir)
    bo.main([*options, "--results", str(whole_dir / "bo.csv")])
    bo, first = _fake_bo_main(monkeypatch, split_dir, fail_after=4)
    with pytest.raises(_Interrupted):
        bo.main([*options, "--results", str(split_dir / "bo.csv")])
    bo, rest = _fake_bo_main(monkeypatch, split_dir)
    bo.main([*options, "--results", str(split_dir / "bo.csv")])

    np.testing.assert_allclose(np.array(first + rest), np.array(whole))


@pytest.mark.parametrize(
    ("changed", "key"),
    [
        (["--seeds", "2"], "seeds"),
        (["--bio-number", "3"], "bio_number"),
        (["--radius", "0.25"], "radius"),
        (["--seed", "1"], "seed"),
        (["--config", "bo_copy"], "config"),
        ("selected_pairs", "selected_pairs"),
        ("value_bounds", "value_bounds"),
    ],
)
def test_resume_refuses_other_settings(monkeypatch, tmp_path, changed, key):
    results = tmp_path / "bo.csv"
    options = ["--results", str(results), "--initial-runs", "1", "--bo-runs", "0"]
    bo, _ = _fake_bo_main(monkeypatch, tmp_path)
    bo.main(options)
    bo, points = _fake_bo_main(monkeypatch, tmp_path)
    shutil.copy(tmp_path / "configs" / "bo.json", tmp_path / "configs" / "bo_copy.json")
    if changed == "selected_pairs":
        monkeypatch.setattr(bo, "SELECTED_PAIRS", bo.SELECTED_PAIRS[::-1])
        changed = []
    elif changed == "value_bounds":
        monkeypatch.setattr(bo, "VALUE_BOUNDS", (-2.0, 2.0))
        changed = []

    with pytest.raises(SystemExit, match=rf"\n  {key}: "):
        bo.main([*options, *changed])
    assert points == []


def test_resume_refuses_a_changed_base_config(monkeypatch, tmp_path):
    results = tmp_path / "bo.csv"
    options = ["--results", str(results), "--initial-runs", "1", "--bo-runs", "0"]
    bo, _ = _fake_bo_main(monkeypatch, tmp_path)
    bo.main(options)
    bo, points = _fake_bo_main(monkeypatch, tmp_path)
    config_path = tmp_path / "configs" / "bo.json"
    config = json.loads(config_path.read_text())
    config["sim"]["seed"] = config["sim"].get("seed", 0) + 1
    config_path.write_text(json.dumps(config))

    with pytest.raises(SystemExit, match="config_sha256"):
        bo.main(options)
    assert points == []


def test_resume_accepts_a_reformatted_base_config(monkeypatch, tmp_path):
    results = tmp_path / "bo.csv"
    options = ["--results", str(results), "--initial-runs", "1", "--bo-runs", "0"]
    bo, _ = _fake_bo_main(monkeypatch, tmp_path)
    bo.main(options)
    bo, points = _fake_bo_main(monkeypatch, tmp_path)
    config_path = tmp_path / "configs" / "bo.json"
    config_path.write_text(json.dumps(json.loads(config_path.read_text()), indent=7) + "\n\n")

    bo.main([*options[:-1], "1"])

    assert len(points) == 1


def test_resume_continues_with_the_same_settings_and_more_runs(monkeypatch, tmp_path):
    results = tmp_path / "bo.csv"
    options = ["--results", str(results), "--initial-runs", "1", "--bo-runs", "0"]
    bo, _ = _fake_bo_main(monkeypatch, tmp_path)
    bo.main(options)
    bo, points = _fake_bo_main(monkeypatch, tmp_path)

    bo.main([*options[:-1], "1"])

    assert len(points) == 1
    assert len(pd.read_csv(results)) == 3


def test_resume_refuses_results_without_settings(monkeypatch, tmp_path):
    results = tmp_path / "bo.csv"
    bo, points = _fake_bo_main(monkeypatch, tmp_path)
    bo.save_result(
        0, np.zeros(len(bo.SELECTED_PAIRS)), 0.2, "x.json", path=results, method="baseline"
    )

    with pytest.raises(SystemExit, match="no run settings"):
        bo.main(["--results", str(results)])
    assert points == []


def test_bo_trial_writes_one_config_per_seed_and_results_file(monkeypatch, tmp_path):
    from types import SimpleNamespace

    bo = _bo(monkeypatch, tmp_path)
    monkeypatch.setattr(bo, "CONFIGS_DIR", tmp_path / "configs")
    monkeypatch.setattr(bo, "interactions_from_vector", lambda base, values: {})
    monkeypatch.setattr(
        bo,
        "parse_json",
        lambda path: (SimpleNamespace(max_dt=1800, tracker=SimpleNamespace(steps=None)), None),
    )
    monkeypatch.setattr(bo, "get_relative_sim_data", lambda sim: None)
    monkeypatch.setattr(bo, "calc_rmse", lambda *args: 0.2)

    for name in ("bo_a", "bo_b"):
        bo.run_trial(
            3,
            np.zeros(len(bo.SELECTED_PAIRS)),
            {},
            None,
            (7, 8),
            config_name="screen",
            results_path=tmp_path / f"{name}.csv",
            method="ei",
        )

    runs = tmp_path / "configs" / "screening_runs"
    for name in ("bo_a", "bo_b"):
        configs = sorted((runs / name).glob("screen_3_*.json"))
        assert [json.loads(p.read_text())["sim"]["seed"] for p in configs] == [7, 8]
        row = pd.read_csv(tmp_path / f"{name}.csv").iloc[0]
        assert row["config_path"] == f"screening_runs/{name}/screen_3_seed7.json"
        assert row["method"] == "ei"
