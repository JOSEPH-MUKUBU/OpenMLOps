"""Chargement centralisé de la configuration OpenMLOps."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("OPENMLOPS_ROOT", "/app"))
if not (ROOT / "configs").exists():
    ROOT = Path(__file__).resolve().parents[1]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_training_config() -> dict[str, Any]:
    return _read_yaml(ROOT / "configs" / "training.yaml")


def load_monitoring_config() -> dict[str, Any]:
    return _read_yaml(ROOT / "configs" / "monitoring.yaml")


def train_mode() -> str:
    return os.environ.get("TRAIN_MODE", "full").strip().lower()


def is_quick_mode() -> bool:
    return train_mode() in {"quick", "debug", "smoke"}


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    if not directory.is_absolute():
        directory = ROOT / directory
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return ROOT / candidate


TRAINING = load_training_config()
MONITORING = load_monitoring_config()
CLASS_NAMES: list[str] = TRAINING["dataset"]["class_names"]
SEED: int = int(TRAINING["seed"])
