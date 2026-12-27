"""Configuration loader with path resolution and environment detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve project-relative paths."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        cfg: Dict[str, Any] = yaml.safe_load(fh)
    cfg["_root"] = str(PROJECT_ROOT)
    return cfg


def resolve_path(cfg: Dict[str, Any], key: str) -> Path:
    """Resolve a path key under `paths:` in config and ensure directory exists."""
    root = Path(cfg.get("_root", PROJECT_ROOT))
    rel = cfg["paths"][key]
    p = root / rel
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_device() -> str:
    """Detect best available PyTorch device (CUDA if available, else CPU)."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
