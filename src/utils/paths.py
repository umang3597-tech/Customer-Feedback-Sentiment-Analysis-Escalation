"""Portable project paths and experiment settings."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def config():
    """Return immutable experiment settings."""
    return json.loads((ROOT / "config/experiment.json").read_text())
