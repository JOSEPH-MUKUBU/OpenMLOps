"""Lance le pipeline de monitoring ZenML (4 étapes)."""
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

from src.pipelines.monitoring_pipeline import monitoring_pipeline  # noqa: E402


if __name__ == "__main__":
    print("[monitor] Démarrage de monitoring_pipeline", flush=True)
    monitoring_pipeline()
    print("[monitor] Pipeline de monitoring terminé.", flush=True)
