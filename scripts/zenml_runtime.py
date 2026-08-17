"""Force l'orchestrateur ZenML local (évite le login REST bloquant)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path


def use_local_orchestrator() -> None:
    os.environ.pop("ZENML_STORE_URL", None)
    os.environ.pop("ZENML_STORE_API_KEY", None)
    os.environ.pop("ZENML_STORE_TYPE", None)
    os.environ["ZENML_ANALYTICS_OPT_IN"] = "false"
    root = Path(os.environ.get("OPENMLOPS_ROOT", "/app"))
    subprocess.run(["zenml", "logout"], cwd=str(root), capture_output=True, check=False)
    subprocess.run(["zenml", "init"], cwd=str(root), capture_output=True, check=False)
