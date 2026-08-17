"""Logging MLflow (tracking + model registry)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow-tracking:5000")


def configure_mlflow(experiment_name: str = "cifar10-cnn") -> None:
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment_name)


def log_paths_as_artifacts(paths: list[str | Path], artifact_path: str | None = None) -> None:
    for path in paths:
        candidate = Path(path)
        if candidate.exists():
            mlflow.log_artifact(str(candidate), artifact_path=artifact_path)


def register_and_transition(
    model_uri: str,
    name: str,
    accuracy: float,
    staging_threshold: float,
    production_threshold: float,
) -> dict[str, Any]:
    """Enregistre le modèle et applique les stages None → Staging → Production."""
    result = mlflow.register_model(model_uri=model_uri, name=name)
    client = MlflowClient()
    stage = "None"
    if accuracy >= production_threshold:
        stage = "Production"
    elif accuracy >= staging_threshold:
        stage = "Staging"

    try:
        client.transition_model_version_stage(
            name=name,
            version=result.version,
            stage=stage if stage != "None" else "None",
            archive_existing_versions=False,
        )
    except Exception:
        # MLflow 2.9+ favorise les alias ; on les pose dans tous les cas.
        pass

    alias = "champion" if stage == "Production" else "challenger" if stage == "Staging" else "candidate"
    try:
        client.set_registered_model_alias(name=name, alias=alias, version=result.version)
    except Exception:
        pass

    client.set_model_version_tag(name, str(result.version), "accuracy", f"{accuracy:.4f}")
    client.set_model_version_tag(name, str(result.version), "stage_policy", stage)
    return {
        "name": name,
        "version": str(result.version),
        "stage": stage,
        "alias": alias,
        "model_uri": model_uri,
    }
