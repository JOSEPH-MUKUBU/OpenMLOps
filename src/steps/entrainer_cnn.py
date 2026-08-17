"""Étape 5 — entrainer_cnn : construction, entraînement et log MLflow."""
from typing import Annotated, Any, Tuple

import numpy as np
from tensorflow import keras
from zenml import log_metadata, step

from src.cnn_model import model_from_config
from src.config import TRAINING, ensure_dir, is_quick_mode
from src.mlflow_utils import configure_mlflow, log_paths_as_artifacts

import mlflow


def _maybe_subsample(
    x: np.ndarray, y: np.ndarray, max_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(x) <= max_samples:
        return x, y
    return x[:max_samples], y[:max_samples]


@step(enable_cache=False)
def entrainer_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[Annotated[str, "model_dir"], Annotated[dict, "history"]]:
    """Entraîne le CNN et journalise hyperparamètres + courbes vers MLflow."""
    cfg = TRAINING
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    pre_cfg = cfg["preprocessing"]
    quick = is_quick_mode()

    epochs = int(train_cfg["quick_epochs"] if quick else train_cfg["epochs"])
    if quick:
        max_samples = int(train_cfg["quick_max_samples"])
        x_train, y_train = _maybe_subsample(x_train, y_train, max_samples)
        x_val, y_val = _maybe_subsample(x_val, y_val, max(500, max_samples // 8))

    configure_mlflow(cfg["mlflow"]["experiment_name"])
    model = model_from_config(cfg)

    callbacks: list[Any] = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=int(train_cfg["early_stopping_patience"]),
            restore_best_weights=True,
            mode="max",
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=float(train_cfg["reduce_lr_factor"]),
            patience=int(train_cfg["reduce_lr_patience"]),
            min_lr=float(train_cfg["min_lr"]),
        ),
    ]

    params = {
        "learning_rate": model_cfg["learning_rate"],
        "batch_size": train_cfg["batch_size"],
        "epochs": epochs,
        "optimizer": model_cfg["optimizer"],
        "architecture": f"conv={model_cfg['conv_filters']}+dense={model_cfg['dense_units']}",
        "dropout": model_cfg["dropout"],
        "augmentation": pre_cfg["augmentation"],
        "train_mode": "quick" if quick else "full",
        "n_train": int(len(x_train)),
        "n_val": int(len(x_val)),
    }

    with mlflow.start_run(run_name="entrainer_cnn", nested=True) as run:
        mlflow.log_params(params)
        try:
            mlflow.tensorflow.autolog(log_models=False)
        except Exception:
            pass

        if pre_cfg["augmentation"]:
            datagen = keras.preprocessing.image.ImageDataGenerator(
                rotation_range=int(pre_cfg["rotation_range"]),
                width_shift_range=float(pre_cfg["width_shift_range"]),
                height_shift_range=float(pre_cfg["height_shift_range"]),
                horizontal_flip=bool(pre_cfg["horizontal_flip"]),
                zoom_range=float(pre_cfg["zoom_range"]),
            )
            flow = datagen.flow(
                x_train,
                y_train,
                batch_size=int(train_cfg["batch_size"]),
                shuffle=True,
                seed=int(cfg["seed"]),
            )
            history = model.fit(
                flow,
                epochs=epochs,
                validation_data=(x_val, y_val),
                callbacks=callbacks,
                verbose=2,
            )
        else:
            history = model.fit(
                x_train,
                y_train,
                batch_size=int(train_cfg["batch_size"]),
                epochs=epochs,
                validation_data=(x_val, y_val),
                callbacks=callbacks,
                verbose=2,
            )

        hist = {k: [float(v) for v in values] for k, values in history.history.items()}
        for metric_name, values in hist.items():
            mlflow.log_metric(metric_name, values[-1])
            if values:
                mlflow.log_metric(f"best_{metric_name}", max(values) if "accuracy" in metric_name else min(values))

        model_dir = ensure_dir("models/cnn_savedmodel")
        model.save(model_dir, include_optimizer=True)
        mlflow.log_param("mlflow_run_id", run.info.run_id)
        log_paths_as_artifacts([model_dir], artifact_path="saved_model")

    log_metadata(
        metadata={
            "epochs_ran": len(hist.get("loss", [])),
            "final_val_accuracy": hist.get("val_accuracy", [None])[-1],
            "model_dir": str(model_dir),
        }
    )
    hist["model_dir"] = str(model_dir)
    hist["mlflow_run_id"] = run.info.run_id
    return str(model_dir), hist
