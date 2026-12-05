"""
Resolve algorithm dataset configs (norm/org paths, dim, attributes).

Configs live under input/newInput/algorithm_input/<config_id>/config.json
Legacy baseline: config_id == "car" -> input/car.txt + carOrg.txt
"""
from __future__ import annotations

import json
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent  # pythonProject
_INPUT_DIR = _PROJECT_ROOT / "input"
_ALGO_INPUT = _INPUT_DIR / "newInput" / "algorithm_input"

DEFAULT_CONFIG_ID = "ukaudi_s42_n100_pool250_near_attrs-year-price-mileage-tax"

LEGACY_CAR = {
    "config_id": "car",
    "seed": None,
    "n": 100,
    "attributes": ["year", "price", "mileage", "tax"],
    "dim": 4,
    "norm_file": "car.txt",
    "org_file": "carOrg.txt",
    "pool_file": None,
}


def list_config_ids() -> list[str]:
    ids = ["car"]
    if _ALGO_INPUT.is_dir():
        for p in sorted(_ALGO_INPUT.iterdir()):
            if p.is_dir() and (p / "config.json").is_file():
                ids.append(p.name)
    return ids


def read_latest_config_id() -> str | None:
    latest = _ALGO_INPUT / "latest_config_id.txt"
    if latest.is_file():
        return latest.read_text(encoding="utf-8").strip() or None
    return None


def load_dataset_config(config_id: str | None = None) -> dict:
    """
    Return config dict with at least: config_id, dim, attributes, norm_file, org_file.
    norm_file / org_file are relative to input/ (for PointSet).
    """
    if not config_id:
        config_id = read_latest_config_id() or DEFAULT_CONFIG_ID

    if config_id == "car":
        return dict(LEGACY_CAR)

    cfg_path = _ALGO_INPUT / config_id / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Dataset config not found: {cfg_path}. "
            f"Run export_algorithm_input.py or use config_id='car'. Available: {list_config_ids()}"
        )
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    for key in ("config_id", "dim", "attributes", "norm_file", "org_file"):
        if key not in cfg:
            raise ValueError(f"config.json missing '{key}': {cfg_path}")
    return cfg


def model_dataset_token(config_id: str) -> str:
    """
    Token embedded in model filenames. Keep filesystem-friendly.
    Config ids already use [a-z0-9_-] mostly; replace any remaining unsafe chars.
    """
    return (
        config_id.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
    )
