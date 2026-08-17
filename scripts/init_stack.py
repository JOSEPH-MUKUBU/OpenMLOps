"""Initialise DVC, ZenML (stack MLflow) et les buckets MinIO — idempotent."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("OPENMLOPS_ROOT", "/app"))


def run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    print(f"[init] {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True, check=False)


def ok_or_exists(result: subprocess.CompletedProcess[str], markers: tuple[str, ...] = ("already", "exists")) -> None:
    if result.returncode == 0:
        if result.stdout:
            print(result.stdout.strip(), flush=True)
        return
    combined = f"{result.stdout}\n{result.stderr}".lower()
    if any(marker in combined for marker in markers):
        print("[init] déjà configuré — ignoré", flush=True)
        return
    if result.stderr:
        print(result.stderr.strip(), flush=True)


def init_git_and_dvc() -> None:
    if not (ROOT / ".git").exists():
        run(["git", "init"])
        run(["git", "config", "user.email", "openmlops@local"])
        run(["git", "config", "user.name", "OpenMLOps"])
    if not (ROOT / ".dvc").exists():
        run(["dvc", "init", "--force"])
    run(["dvc", "remote", "add", "-d", "minio", "s3://dvc-data"], check=False)
    run(["dvc", "remote", "modify", "minio", "endpointurl", os.environ.get("DVC_S3_ENDPOINT_URL", "http://minio:9000")])
    run(["dvc", "remote", "modify", "minio", "use_ssl", "false"])
    run(["dvc", "remote", "modify", "minio", "access_key_id", os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin")])
    run(["dvc", "remote", "modify", "minio", "secret_access_key", os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin")])


def connect_zenml() -> None:
    """Les pipelines tournent en local. Le serveur ZenML reste un dashboard."""
    os.environ.pop("ZENML_STORE_URL", None)
    os.environ.pop("ZENML_STORE_API_KEY", None)
    os.environ.setdefault("ZENML_ANALYTICS_OPT_IN", "false")
    run(["zenml", "logout"])
    print("[init] Orchestrateur ZenML local (serveur : dashboard http://localhost:8080).", flush=True)


def register_stack() -> None:
    tracking = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-tracking:5000")
    ok_or_exists(run(["zenml", "init"]))
    ok_or_exists(
        run(
            [
                "zenml",
                "experiment-tracker",
                "register",
                "mlflow_tracker",
                "--flavor=mlflow",
                f"--tracking_uri={tracking}",
                "--tracking_username=admin",
                "--tracking_password=admin",
            ]
        )
    )
    ok_or_exists(
        run(
            [
                "zenml",
                "stack",
                "register",
                "openmlops",
                "-a",
                "default",
                "-o",
                "default",
                "-e",
                "mlflow_tracker",
            ]
        )
    )
    run(["zenml", "stack", "set", "openmlops"])
    run(["zenml", "stack", "describe"])


def ensure_buckets() -> None:
    try:
        from src.minio_utils import ensure_bucket

        for name in (
            os.environ.get("DVC_BUCKET", "dvc-data"),
            os.environ.get("MLFLOW_BUCKET", "mlflow-artifacts"),
            os.environ.get("MONITORING_BUCKET", "monitoring"),
        ):
            ensure_bucket(name)
            print(f"[init] bucket {name} OK", flush=True)
    except Exception as exc:
        print(f"[init] buckets: {exc}", flush=True)


def main() -> None:
    os.chdir(ROOT)
    init_git_and_dvc()
    ensure_buckets()
    connect_zenml()
    try:
        register_stack()
    except Exception as exc:
        print(f"[init] stack ZenML: {exc}", flush=True)
    print("[init] Stack OpenMLOps prête.", flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
