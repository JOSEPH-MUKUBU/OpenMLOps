"""Décision de réentraînement à partir d'un rapport de dérive."""
from __future__ import annotations

from typing import Any


def decide_retraining(
    drift_share: float,
    dataset_drift: bool,
    accuracy_drop: float | None,
    drift_share_threshold: float = 0.50,
    accuracy_drop_threshold: float = 0.05,
    mode: str = "automatic",
) -> dict[str, Any]:
    reasons: list[str] = []
    if dataset_drift or drift_share >= drift_share_threshold:
        reasons.append(
            f"data_drift (share={drift_share:.3f}, seuil={drift_share_threshold:.3f})"
        )
    if accuracy_drop is not None and accuracy_drop >= accuracy_drop_threshold:
        reasons.append(
            f"concept_drift (baisse accuracy={accuracy_drop:.3f}, seuil={accuracy_drop_threshold:.3f})"
        )

    should_retrain = bool(reasons)
    if not should_retrain:
        action = "maintain"
    elif mode == "automatic":
        action = "retrain_automatic"
    else:
        action = "retrain_pending_approval"

    return {
        "should_retrain": should_retrain,
        "action": action,
        "mode": mode,
        "reasons": reasons,
        "drift_share": float(drift_share),
        "dataset_drift": bool(dataset_drift),
        "accuracy_drop": None if accuracy_drop is None else float(accuracy_drop),
    }


def extract_drift_metrics(report_dict: dict[str, Any]) -> tuple[float, bool]:
    """Parse le JSON Evidently (API 0.4.x) pour extraire share + dataset_drift."""
    drift_share = 0.0
    dataset_drift = False
    for metric in report_dict.get("metrics", []):
        result = metric.get("result") or {}
        if "share_of_drifted_columns" in result:
            drift_share = float(result.get("share_of_drifted_columns") or 0.0)
            dataset_drift = bool(result.get("dataset_drift", drift_share >= 0.5))
            break
        nested = result.get("drift_by_columns") or {}
        if nested:
            drifted = [v for v in nested.values() if v.get("drift_detected")]
            drift_share = len(drifted) / max(len(nested), 1)
            dataset_drift = drift_share >= 0.5
            break
    return drift_share, dataset_drift
