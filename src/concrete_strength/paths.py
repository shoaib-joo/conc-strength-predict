"""Project paths and config loading.

Everything is resolved against the repository root, so notebooks, the CLI,
the API and the tests all see the same files regardless of working directory.
Set ``CONCRETE_STRENGTH_ROOT`` to point at a different checkout (e.g. in Docker).
"""

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("CONCRETE_STRENGTH_ROOT", Path(__file__).resolve().parents[2]))

CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"

UCI_CONFIG = CONFIG_DIR / "uci.json"
UHPC_CONFIG = CONFIG_DIR / "uhpc.json"
# Hyperparameters found by the grid searches in notebooks/uhpc (read and updated there).
BEST_PARAMS_PATH = CONFIG_DIR / "uhpc_best_params.json"


def load_config(name_or_path):
    """Load a JSON config by name ("uci", "uhpc") or path.

    Every ``*filepath`` entry is stored relative to the repo root and returned
    as an absolute path string.
    """
    path = Path(name_or_path)
    if path.suffix != ".json":
        path = CONFIG_DIR / f"{name_or_path}.json"
    with open(path) as f:
        config = json.load(f)
    for key, value in config.items():
        if key.endswith("filepath") and isinstance(value, str):
            config[key] = str(ROOT / value)
    return config


def load_best_params(key="recoded_50"):
    """Tuned KNN / SVR / NuSVR hyperparameters for a UHPC dataset variant."""
    with open(BEST_PARAMS_PATH) as f:
        return json.load(f)["best_params"][key]
