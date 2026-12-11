"""Smoke tests for examples/: every script imports, and builds (not runs) its simulation."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cellular_automata.Sim import CellularAutomaton

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
EXAMPLES = sorted(EXAMPLES_DIR.glob("*.py"))
BUILDABLE = ["sim_no_render", "CA_diffusion", "CA_interaction", "CA_drift_sim"]
TINY_SIZE = (4, 4, 4)


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_example_imports(path: Path):
    _load(path)


@pytest.mark.parametrize("name", BUILDABLE)
def test_example_builds_simulation(name: str):
    module = _load(EXAMPLES_DIR / f"{name}.py")

    ca_sim = module.build_sim(TINY_SIZE)

    assert isinstance(ca_sim, CellularAutomaton)
    ca_sim.step()
    assert ca_sim.step_no == 1


def test_ca_sim_headless_loop_stops_at_max_steps():
    ca_sim_script = _load(EXAMPLES_DIR / "CA_sim.py")
    ca_sim = _load(EXAMPLES_DIR / "sim_no_render.py").build_sim(TINY_SIZE, max_steps=3)

    ca_sim_script.run_headless(ca_sim)

    assert ca_sim.step_no == 3


@pytest.mark.parametrize(
    ("fps", "duration", "n_frames", "expected_ms"),
    [(10.0, None, 2, 100), (4.0, None, 3, 250), (10.0, 1.0, 4, 250)],
)
def test_generate_gif_writes_frame_duration_in_milliseconds(
    tmp_path: Path, fps: float, duration: float | None, n_frames: int, expected_ms: int
):
    from PIL import Image

    gif_script = _load(EXAMPLES_DIR / "generate_gif.py")
    frames = [np.full((4, 4, 3), 60 * i, dtype=np.uint8) for i in range(n_frames)]
    output_path = tmp_path / "out.gif"

    frame_ms = gif_script.frame_duration_ms(n_frames, fps=fps, duration=duration)
    gif_script.write_gif(output_path, frames, frame_ms, loop=0)

    assert Image.open(output_path).info.get("duration") == expected_ms
