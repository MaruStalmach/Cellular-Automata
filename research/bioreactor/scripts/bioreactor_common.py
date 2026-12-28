"""Paths and config helpers shared by the bioreactor scripts."""

from pathlib import Path

from cellular_automata.config.Parser import load_config

STUDY_DIR = Path(__file__).resolve().parents[1]
CONFIGS_DIR = STUDY_DIR / "configs"


def load_interactions(config_name: str, configs_dir: Path = CONFIGS_DIR) -> dict:
    """The SpeciesInteraction coefficients in `<configs_dir>/<config_name>.json` (`extends` resolved)."""
    config_path = configs_dir / f"{config_name}.json"
    config = load_config(config_path)
    for rule in config["rules"]:
        if rule.get("name") == "SpeciesInteraction":
            return rule["args"]["interactions"]
    raise ValueError(f"SpeciesInteraction rule was not found in {config_path}.")
