from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


Config = Dict[str, Any]


def load_config(path: str | Path) -> Config:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Config must parse to a dictionary: {config_path}")
    config["_config_path"] = str(config_path)
    return config


def parse_config_arg(description: str) -> Config:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()
    return load_config(args.config)
