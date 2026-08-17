"""Étape 7 — enregistrer_modele : Model Registry MLflow + stages."""
from typing import Annotated, Tuple

import mlflow
import mlflow.tensorflow
from tensorflow import keras
from zenml import log_metadata, step

from src.config import TRAINING
from src.mlflow_utils import configure_mlflow, register_and_transition


@step(enable_cache=False)
def enregistrer_modele(
    model_dir: str,
    evaluation: dict,
) -> Tuple[Annotated[dict, "registry_info"], Annotated[str, "model_dir"]]:
    """Enregistre le modèle dans le registry MLflow et applique Staging/Production."""
    cfg = TRAINING["mlflow"]
    accuracy = float(evaluation["accuracy"])
    configure_mlflow(cfg["experiment_name"])
    model = keras.models.load_model(model_dir)

    with mlflow.start_run(run_name="enregistrer_modele", nested=True) as run:
        mlflow.log_metric("registered_accuracy", accuracy)
        mlflow.tensorflow.log_model(model, artifact_path="model")
        model_uri = f"runs:/{run.info.run_id}/model"
        info = register_and_transition(
            model_uri=model_uri,
            name=cfg["registered_model_name"],
            accuracy=accuracy,
            staging_threshold=float(cfg["staging_threshold"]),
            production_threshold=float(cfg["production_threshold"]),
        )
        info["run_id"] = run.info.run_id
        mlflow.log_params(
            {
                "registry_name": info["name"],
                "registry_version": info["version"],
                "registry_stage": info["stage"],
            }
        )

    log_metadata(metadata=info)
    return info, model_dir
