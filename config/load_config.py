"""load_configs.py module

This is essentially a convenient interface for
reading any configuration parameters, moved to config.json
in dot notation,
    config.categoryA.subcategoryB.myParameter,
instead of python's usual more verbose nested dictionary call
"""

import json
from pathlib import Path
from types import SimpleNamespace

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file, object_hook=lambda d: SimpleNamespace(**d))
