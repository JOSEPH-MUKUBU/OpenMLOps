"""Étape 3 — donnees_fractionnees : split stratifié 70/15/15."""
from typing import Annotated, Tuple

import numpy as np
from zenml import log_metadata, step

from src.config import SEED, TRAINING, ensure_dir
from src.data_utils import stratified_split


@step
def donnees_fractionnees(
    images: np.ndarray,
    labels: np.ndarray,
) -> Tuple[
    Annotated[np.ndarray, "x_train"],
    Annotated[np.ndarray, "y_train"],
    Annotated[np.ndarray, "x_val"],
    Annotated[np.ndarray, "y_val"],
    Annotated[np.ndarray, "x_test"],
    Annotated[np.ndarray, "y_test"],
]:
    """Split stratifié reproductible (seed fixe)."""
    split_cfg = TRAINING["split"]
    splits = stratified_split(
        images,
        labels,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        seed=SEED,
    )

    processed = ensure_dir(TRAINING["dataset"]["processed_dir"])
    for key, array in splits.items():
        np.save(processed / f"{key}.npy", array)

    log_metadata(
        metadata={
            "n_train": int(len(splits["x_train"])),
            "n_val": int(len(splits["x_val"])),
            "n_test": int(len(splits["x_test"])),
            "seed": SEED,
        }
    )
    return (
        splits["x_train"],
        splits["y_train"],
        splits["x_val"],
        splits["y_val"],
        splits["x_test"],
        splits["y_test"],
    )
