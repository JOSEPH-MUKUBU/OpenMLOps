"""Étape 4 monitoring — stocker_monitoring_artifacts."""
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import mlflow
from zenml import log_metadata, step

from src.config import MONITORING, TRAINING, resolve_path
from src.minio_utils import upload_file
from src.mlflow_utils import configure_mlflow, log_paths_as_artifacts


@step(enable_cache=False)
def stocker_monitoring_artifacts(
    inference_log_path: str,
    html_report: str,
    decision: dict,
) -> Annotated[dict, "archived"]:
    """Archive rapports, logs et décisions dans MinIO + MLflow."""
    bucket = os.environ.get("MONITORING_BUCKET", "monitoring")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_report = resolve_path(MONITORING["evidently"]["report_dir"]) / MONITORING["evidently"]["json_report"]
    flag_path = resolve_path(MONITORING["retraining"]["trigger_flag"])

    candidates = [
        Path(inference_log_path),
        Path(html_report),
        json_report,
        flag_path,
    ]
    uploaded = []
    for path in candidates:
        if path.exists():
            key = f"{stamp}/{path.name}"
            uploaded.append(upload_file(path, bucket, key))

    configure_mlflow(TRAINING["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="monitoring_artifacts", nested=True):
        mlflow.log_params(
            {
                "decision_action": decision.get("action"),
                "should_retrain": decision.get("should_retrain"),
                "retrain_launched": decision.get("retrain_launched"),
            }
        )
        if decision.get("drift_share") is not None:
            mlflow.log_metric("drift_share", float(decision["drift_share"]))
        if decision.get("accuracy_drop") is not None:
            mlflow.log_metric("accuracy_drop", float(decision["accuracy_drop"]))
        log_paths_as_artifacts([p for p in candidates if p.exists()], artifact_path="monitoring")

    archived = {
        "s3_uris": uploaded,
        "decision": decision.get("action"),
        "timestamp": stamp,
    }
    log_metadata(metadata=archived)
    return archived
