"""Étape 8 — export_model : export ONNX (et SavedModel de secours)."""
from pathlib import Path
from typing import Annotated

import numpy as np
import tensorflow as tf
from tensorflow import keras
from zenml import log_metadata, step

import mlflow

from src.config import TRAINING, ensure_dir
from src.mlflow_utils import configure_mlflow, log_paths_as_artifacts
from src.minio_utils import upload_file
import os


@step(enable_cache=False)
def export_model(
    model_dir: str,
    registry_info: dict,
) -> Annotated[dict, "export_info"]:
    """Exporte le modèle en ONNX (interopérable hors de l'environnement d'entraînement)."""
    export_cfg = TRAINING["export"]
    output_dir = ensure_dir(export_cfg["output_dir"])
    onnx_path = output_dir / "cifar10_cnn.onnx"
    saved_dir = ensure_dir(output_dir / "saved_model")

    model = keras.models.load_model(model_dir)
    model.save(saved_dir)

    spec = (tf.TensorSpec((None, 32, 32, 3), tf.float32, name="image"),)
    try:
        import tf2onnx

        model_proto, _ = tf2onnx.convert.from_keras(
            model,
            input_signature=spec,
            opset=int(export_cfg["opset"]),
            output_path=str(onnx_path),
        )
        onnx_ok = Path(onnx_path).exists()
        del model_proto
    except Exception as exc:  # pragma: no cover - fallback SavedModel
        onnx_ok = False
        onnx_path = output_dir / "export_onnx_error.txt"
        onnx_path.write_text(str(exc), encoding="utf-8")

    if onnx_ok:
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            dummy = np.zeros((1, 32, 32, 3), dtype=np.float32)
            input_name = session.get_inputs()[0].name
            _ = session.run(None, {input_name: dummy})
            runtime_check = True
        except Exception:
            runtime_check = False
    else:
        runtime_check = False

    bucket = os.environ.get("MLFLOW_BUCKET", "mlflow-artifacts")
    uploaded = []
    if onnx_ok:
        uploaded.append(upload_file(onnx_path, bucket, "exports/cifar10_cnn.onnx"))

    configure_mlflow(TRAINING["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="export_model", nested=True):
        log_paths_as_artifacts(
            [p for p in [onnx_path, saved_dir] if Path(p).exists()],
            artifact_path="export",
        )
        mlflow.log_params(
            {
                "export_format": "onnx" if onnx_ok else "savedmodel",
                "onnx_runtime_check": runtime_check,
                "registry_version": registry_info.get("version"),
            }
        )

    info = {
        "onnx_path": str(onnx_path) if onnx_ok else None,
        "savedmodel_path": str(saved_dir),
        "onnx_ok": onnx_ok,
        "runtime_check": runtime_check,
        "s3_uris": uploaded,
        "registry": registry_info,
    }
    log_metadata(metadata={k: v for k, v in info.items() if k != "registry"})
    return info
