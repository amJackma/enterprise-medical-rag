import os
import yaml
from pathlib import Path


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """
    Load YAML configuration file.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def ensure_directories(paths: list):
    """
    Ensure required directories exist.
    """
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)
