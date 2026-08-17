"""Lance le pipeline d'entraînement ZenML (8 étapes)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("OPENMLOPS_ROOT", "/app"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from zenml_runtime import use_local_orchestrator  # noqa: E402

use_local_orchestrator()

from src.pipelines.training_pipeline import pipeline_entrainement  # noqa: E402


if __name__ == "__main__":
    print("[train] Démarrage de pipeline_entrainement", flush=True)
    pipeline_entrainement()
    print("[train] Pipeline d'entraînement terminé.", flush=True)
