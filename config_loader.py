"""
YAML configuration loader for the acoustic positioning simulation.

Config layout:
    config/
      vehicle_dimensions.yaml   — AUV + ship physical properties
      sim_ui.yaml               — Pygame display parameters
      filter_params/
        1_receiver.yaml         — filter/channel tuning for 1 receiver
        2_receivers.yaml        — filter/channel tuning for 2 receivers
"""

import os
import numpy as np
import yaml
from typing import Optional

_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")


def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def load_vehicle_config(path: Optional[str] = None) -> dict:
    """Load vehicle_dimensions.yaml."""
    if path is None:
        path = os.path.join(_CONFIG_DIR, "vehicle_dimensions.yaml")
    return _load_yaml(path)


def load_filter_config(name_or_path: str = "2_receivers") -> dict:
    """Load a filter_params YAML file.

    Args:
        name_or_path: Either a bare name like "2_receivers" (resolved
            relative to config/filter_params/) or a full path.
    """
    if os.path.isfile(name_or_path):
        return _load_yaml(name_or_path)
    # Try as a name inside filter_params/
    candidate = os.path.join(_CONFIG_DIR, "filter_params", name_or_path)
    if not candidate.endswith(".yaml"):
        candidate += ".yaml"
    return _load_yaml(candidate)


def load_ui_config(path: Optional[str] = None) -> dict:
    """Load sim_ui.yaml."""
    if path is None:
        path = os.path.join(_CONFIG_DIR, "sim_ui.yaml")
    return _load_yaml(path)


def list_filter_configs() -> list[str]:
    """Return sorted list of available filter config names (without .yaml)."""
    d = os.path.join(_CONFIG_DIR, "filter_params")
    if not os.path.isdir(d):
        return []
    names = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".yaml"):
            names.append(f[:-5])
    return names


# ---- helpers ----

def cfg_color(lst) -> tuple:
    """Convert [r, g, b] list from YAML to a Pygame-friendly tuple."""
    return tuple(int(c) for c in lst)


def cfg_diag_cov(lst) -> np.ndarray:
    """Convert a list like [1.0, 1.0, 0.5, 0.5] to np.diag(...)."""
    return np.diag(np.array(lst, dtype=np.float64))
