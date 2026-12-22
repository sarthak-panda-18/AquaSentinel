"""Shared YAML configuration loader for ml-training dataset scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


ML_TRAINING_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ML_TRAINING_ROOT / "configs" / "dataset_config.yaml"


def load_config(config_path: Path | None = None) -> Dict[str, Any]:
    path = config_path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(cfg_rel: str, base_dir: Path | None = None) -> Path:
    root = base_dir or ML_TRAINING_ROOT
    p = Path(cfg_rel)
    return p if p.is_absolute() else root / p
