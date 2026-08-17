"""Étape 2 — valider_donnees : validation de schéma et rejet si invalide."""
import json
from typing import Annotated, Tuple

import numpy as np
from zenml import log_metadata, step

from src.config import ensure_dir
from src.data_utils import validate_dataset


@step
def valider_donnees(
    images: np.ndarray,
    labels: np.ndarray,
) -> Tuple[
    Annotated[np.ndarray, "images_valides"],
    Annotated[np.ndarray, "labels_valides"],
    Annotated[dict, "rapport_validation"],
]:
    """Valide dimensions, types, valeurs manquantes et corruption."""
    report = validate_dataset(images, labels)
    report_dir = ensure_dir("artifacts")
    report_path = report_dir / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log_metadata(metadata={"validation_valid": report["valid"], "n_errors": len(report["errors"])})
    if not report["valid"]:
        raise ValueError(f"Données invalides: {report['errors']}")

    return images, labels, report
