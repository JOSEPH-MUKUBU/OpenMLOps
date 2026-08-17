"""Attend que MinIO, MLflow et ZenML répondent avant d'initialiser la stack."""
from __future__ import annotations

import os
import sys
import time
import urllib.error
import urllib.request

TARGETS = [
    ("MinIO", os.environ.get("MINIO_ENDPOINT", "http://minio:9000") + "/minio/health/live"),
    ("MLflow", os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-tracking:5000") + "/health"),
    ("ZenML", os.environ.get("ZENML_SERVER_URL", "http://zenml-server:8080") + "/health"),
]


def ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=4) as response:
            return 200 <= response.status < 500
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        return False


def main() -> None:
    timeout = int(os.environ.get("WAIT_TIMEOUT", "180"))
    start = time.time()
    pending = list(TARGETS)
    print("[wait] Attente des services Docker...", flush=True)
    while pending and (time.time() - start) < timeout:
        still = []
        for name, url in pending:
            if ready(url):
                print(f"[wait] {name} OK ({url})", flush=True)
            else:
                still.append((name, url))
        pending = still
        if pending:
            time.sleep(3)
    if pending:
        leftover = ", ".join(name for name, _ in pending)
        print(f"[wait] Timeout — services non prêts: {leftover}", flush=True)
        # ZenML healthcheck peut varier selon l'image : on n'échoue pas durement.
        if any(name != "ZenML" for name, _ in pending):
            sys.exit(1)
        print("[wait] Poursuite malgré ZenML (dashboard éventuellement encore en démarrage).", flush=True)
    print("[wait] Services disponibles.", flush=True)


if __name__ == "__main__":
    main()
