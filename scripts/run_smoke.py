"""Smoke tests des pipelines (sans entraînement complet)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("OPENMLOPS_ROOT", "/app"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

os.environ["TRAIN_MODE"] = "quick"

from zenml_runtime import use_local_orchestrator  # noqa: E402

use_local_orchestrator()

from src.pipelines.training_pipeline import pipeline_entrainement  # noqa: E402


if __name__ == "__main__":
    print("[smoke] TRAIN_MODE=quick — pipeline d'entraînement réduit", flush=True)
    pipeline_entrainement()
    print("[smoke] OK", flush=True)
