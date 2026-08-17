"""Étape 1 monitoring — collect_inference_data."""
import json
from datetime import datetime, timezone
from typing import Annotated, Tuple

import numpy as np
import pandas as pd
from tensorflow import keras
from zenml import log_metadata, step

from src.config import MONITORING, TRAINING, ensure_dir, resolve_path
from src.data_utils import apply_simulated_drift, image_feature_frame, normalize_labels


@step(enable_cache=False)
def collect_inference_data() -> Tuple[
    Annotated[str, "inference_log_path"],
    Annotated[str, "reference_features_path"],
]:
    """Collecte (ou simule) des logs d'inférence production au format Parquet."""
    inf_cfg = MONITORING["inference"]
    log_dir = ensure_dir(inf_cfg["log_dir"])
    processed = resolve_path(TRAINING["dataset"]["processed_dir"])
    raw_dir = resolve_path(TRAINING["dataset"]["raw_dir"])
    model_dir = resolve_path("models/cnn_savedmodel")

    x_test_path = processed / "x_test.npy"
    if x_test_path.exists():
        x_test = np.load(x_test_path)
        y_test = normalize_labels(np.load(processed / "y_test.npy"))
        x_train = np.load(processed / "x_train.npy")
        y_train = normalize_labels(np.load(processed / "y_train.npy"))
    else:
        images = np.load(raw_dir / TRAINING["dataset"]["images_file"])
        labels = normalize_labels(np.load(raw_dir / TRAINING["dataset"]["labels_file"]))
        split = int(len(images) * 0.8)
        x_train, y_train = images[:split], labels[:split]
        x_test, y_test = images[split:], labels[split:]

    sample_size = min(int(inf_cfg["sample_size"]), len(x_test), len(x_train))
    x_prod = x_test[:sample_size]
    y_prod = y_test[:sample_size]
    x_ref = x_train[:sample_size]
    y_ref = y_train[:sample_size]

    if inf_cfg.get("simulate_drift"):
        x_prod = apply_simulated_drift(
            x_prod,
            noise_std=float(inf_cfg["drift_noise_std"]),
            brightness_shift=float(inf_cfg["brightness_shift"]),
            seed=int(TRAINING["seed"]) + 7,
        )

    x_prod_norm = x_prod.astype(np.float32) / 255.0
    if model_dir.exists():
        model = keras.models.load_model(model_dir)
        y_pred = np.argmax(model.predict(x_prod_norm, batch_size=128, verbose=0), axis=1)
    else:
        y_pred = y_prod.copy()

    now = datetime.now(timezone.utc).isoformat()
    features = image_feature_frame(x_prod, labels=y_prod, predictions=y_pred)
    features.insert(0, "timestamp", now)
    features.insert(1, "source", "production_simulated" if inf_cfg.get("simulate_production") else "production")

    log_path = log_dir / inf_cfg["log_file"]
    features.to_parquet(log_path, index=False)

    ref_features = image_feature_frame(x_ref, labels=y_ref, predictions=y_ref)
    ref_path = log_dir / "reference_features.parquet"
    ref_features.to_parquet(ref_path, index=False)

    meta = {
        "n_inference": int(len(features)),
        "simulate_drift": bool(inf_cfg.get("simulate_drift")),
        "collected_at": now,
        "log_path": str(log_path),
    }
    (log_dir / "collection_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log_metadata(metadata=meta)
    return str(log_path), str(ref_path)
