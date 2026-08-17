"""Utilitaires de validation, split, prétraitement et statistiques d'images."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CIFAR_SHAPE = (32, 32, 3)
VALID_LABELS = set(range(10))


def normalize_labels(labels: np.ndarray) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr.astype(np.int64)


def validate_dataset(images: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Vérifie schéma, types, plages et corruption (NaN / inf)."""
    images = np.asarray(images)
    labels = normalize_labels(labels)
    errors: list[str] = []
    warnings: list[str] = []

    if images.ndim != 4:
        errors.append(f"Les images doivent être 4D (N,H,W,C), reçu {images.ndim}D")
    else:
        _, height, width, channels = images.shape
        if (height, width, channels) != CIFAR_SHAPE:
            errors.append(
                f"Dimensions attendues {CIFAR_SHAPE}, reçu {(height, width, channels)}"
            )

    if len(images) != len(labels):
        errors.append(
            f"Incohérence N images={len(images)} vs N labels={len(labels)}"
        )

    if np.isnan(images).any() or np.isinf(images).any():
        errors.append("Valeurs NaN ou infinies détectées dans les images")
    if np.isnan(labels.astype(float)).any():
        errors.append("Valeurs manquantes dans les labels")

    unique = set(np.unique(labels).tolist())
    unexpected = unique - VALID_LABELS
    if unexpected:
        errors.append(f"Labels hors plage 0-9: {sorted(unexpected)}")
    missing_classes = VALID_LABELS - unique
    if missing_classes:
        warnings.append(f"Classes absentes: {sorted(missing_classes)}")

    if images.size:
        vmin, vmax = float(np.min(images)), float(np.max(images))
        if vmin < 0 or vmax > 255:
            errors.append(f"Pixels hors plage [0, 255]: min={vmin}, max={vmax}")

    return {
        "valid": len(errors) == 0,
        "n_samples": int(len(images)),
        "image_shape": list(images.shape[1:]) if images.ndim == 4 else None,
        "dtype": str(images.dtype),
        "label_dtype": str(labels.dtype),
        "n_classes": int(len(unique)),
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
        "errors": errors,
        "warnings": warnings,
    }


def stratified_split(
    images: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Split stratifié reproductible 70/15/15 (ratios configurables)."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Les ratios train/val/test doivent sommer à 1")

    labels = normalize_labels(labels)
    test_size = test_ratio
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        images,
        labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )
    relative_val = val_ratio / (train_ratio + val_ratio)
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval,
        y_trainval,
        test_size=relative_val,
        random_state=seed,
        stratify=y_trainval,
    )
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": x_test,
        "y_test": y_test,
    }


def preprocess_images(images: np.ndarray, rescale: float = 255.0) -> np.ndarray:
    return np.asarray(images, dtype=np.float32) / float(rescale)


def one_hot(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    labels = normalize_labels(labels)
    return np.eye(num_classes, dtype=np.float32)[labels]


def image_feature_frame(
    images: np.ndarray,
    labels: np.ndarray | None = None,
    predictions: np.ndarray | None = None,
) -> pd.DataFrame:
    """Statistiques par image pour Evidently (drift tabulaire sur features visuelles)."""
    arr = np.asarray(images)
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32)
    if arr.max() <= 1.5:
        arr = arr * 255.0

    means = arr.mean(axis=(1, 2))
    stds = arr.std(axis=(1, 2))
    brightness = arr.mean(axis=(1, 2, 3))
    contrast = arr.std(axis=(1, 2, 3))
    frame = pd.DataFrame(
        {
            "mean_r": means[:, 0],
            "mean_g": means[:, 1],
            "mean_b": means[:, 2],
            "std_r": stds[:, 0],
            "std_g": stds[:, 1],
            "std_b": stds[:, 2],
            "brightness": brightness,
            "contrast": contrast,
        }
    )
    if labels is not None:
        frame["target"] = normalize_labels(labels)
    if predictions is not None:
        frame["prediction"] = normalize_labels(predictions)
    return frame


def apply_simulated_drift(
    images: np.ndarray,
    noise_std: float = 25.0,
    brightness_shift: float = 40.0,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    drifted = images.astype(np.float32)
    drifted = drifted + rng.normal(0.0, noise_std, size=drifted.shape)
    drifted = drifted + brightness_shift
    return np.clip(drifted, 0, 255).astype(np.uint8)
