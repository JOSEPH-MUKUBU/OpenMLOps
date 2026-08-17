"""Étape 6 — evaluer : métriques test + artefacts MLflow."""
import json
from typing import Annotated, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tensorflow import keras
from zenml import log_metadata, step

import mlflow

from src.config import CLASS_NAMES, TRAINING, ensure_dir
from src.mlflow_utils import configure_mlflow, log_paths_as_artifacts


@step(enable_cache=False)
def evaluer(
    model_dir: str,
    x_test: np.ndarray,
    y_test: np.ndarray,
    history: dict,
) -> Tuple[Annotated[dict, "rapport_evaluation"], Annotated[str, "model_dir"]]:
    """Calcule accuracy, precision, recall, F1 et la matrice de confusion."""
    model = keras.models.load_model(model_dir)
    y_prob = model.predict(x_test, batch_size=128, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.argmax(y_test, axis=1) if y_test.ndim == 2 else y_test.reshape(-1)

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    try:
        roc_auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        roc_auc = None

    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred)

    artifacts_dir = ensure_dir("artifacts/evaluation")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion — CIFAR-10")
    fig.tight_layout()
    cm_path = artifacts_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=120)
    plt.close(fig)

    if history.get("accuracy") and history.get("val_accuracy"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(history["accuracy"], label="train")
        axes[0].plot(history["val_accuracy"], label="val")
        axes[0].set_title("Accuracy")
        axes[0].legend()
        axes[1].plot(history.get("loss", []), label="train")
        axes[1].plot(history.get("val_loss", []), label="val")
        axes[1].set_title("Loss")
        axes[1].legend()
        fig.tight_layout()
        curves_path = artifacts_dir / "learning_curves.png"
        fig.savefig(curves_path, dpi=120)
        plt.close(fig)
    else:
        curves_path = None

    evaluation = {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "roc_auc_ovr": roc_auc,
        "n_test": int(len(y_true)),
        "meets_os01": accuracy >= float(TRAINING["training"]["accuracy_threshold"]),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "model_dir": model_dir,
    }
    report_path = artifacts_dir / "evaluation_report.json"
    serializable = {k: v for k, v in evaluation.items() if k != "classification_report"}
    serializable["classification_report"] = report
    report_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    baseline_path = ensure_dir("artifacts") / "baseline_metrics.json"
    baseline_path.write_text(
        json.dumps({"test_accuracy": accuracy, "f1_macro": f1}, indent=2),
        encoding="utf-8",
    )

    configure_mlflow(TRAINING["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="evaluer", nested=True):
        mlflow.log_metrics(
            {
                "test_accuracy": accuracy,
                "test_precision_macro": precision,
                "test_recall_macro": recall,
                "test_f1_macro": f1,
                **({"test_roc_auc_ovr": roc_auc} if roc_auc is not None else {}),
            }
        )
        artifacts = [cm_path, report_path, baseline_path]
        if curves_path:
            artifacts.append(curves_path)
        log_paths_as_artifacts(artifacts, artifact_path="evaluation")

    log_metadata(
        metadata={
            "test_accuracy": accuracy,
            "f1_macro": f1,
            "meets_os01": evaluation["meets_os01"],
        }
    )
    return evaluation, model_dir
