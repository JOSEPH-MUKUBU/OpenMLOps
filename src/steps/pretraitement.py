"""Étape 4 — pretraitement : normalisation, encodage, préparation augmentation."""
from typing import Annotated, Tuple

import numpy as np
from zenml import log_metadata, step

from src.config import TRAINING
from src.data_utils import one_hot, preprocess_images


@step
def pretraitement(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[
    Annotated[np.ndarray, "x_train_p"],
    Annotated[np.ndarray, "y_train_p"],
    Annotated[np.ndarray, "x_val_p"],
    Annotated[np.ndarray, "y_val_p"],
    Annotated[np.ndarray, "x_test_p"],
    Annotated[np.ndarray, "y_test_p"],
]:
    """Normalise les pixels [0-255] → [0-1] et encode les labels (one-hot)."""
    rescale = float(TRAINING["preprocessing"]["rescale"])
    num_classes = int(TRAINING["dataset"]["num_classes"])

    x_train_p = preprocess_images(x_train, rescale=rescale)
    x_val_p = preprocess_images(x_val, rescale=rescale)
    x_test_p = preprocess_images(x_test, rescale=rescale)
    y_train_p = one_hot(y_train, num_classes)
    y_val_p = one_hot(y_val, num_classes)
    y_test_p = one_hot(y_test, num_classes)

    log_metadata(
        metadata={
            "rescale": rescale,
            "augmentation": bool(TRAINING["preprocessing"]["augmentation"]),
            "pixel_min": float(x_train_p.min()),
            "pixel_max": float(x_train_p.max()),
        }
    )
    return x_train_p, y_train_p, x_val_p, y_val_p, x_test_p, y_test_p
