"""Étape 3 monitoring — trigger_decision."""
import json
import os
from typing import Annotated

import pandas as pd
from sklearn.metrics import accuracy_score
from zenml import log_metadata, step

from src.config import MONITORING, resolve_path
from src.drift_utils import decide_retraining


@step(enable_cache=False)
def trigger_decision(
    drift_metrics: dict,
    inference_log_path: str,
) -> Annotated[dict, "decision"]:
    """Décide réentraîner / maintenir selon les seuils configurables."""
    retrain_cfg = MONITORING["retraining"]
    baseline_path = resolve_path(MONITORING["baseline"]["metrics_file"])
    logs = pd.read_parquet(inference_log_path)

    accuracy_drop = None
    prod_accuracy = None
    if {"target", "prediction"}.issubset(logs.columns):
        prod_accuracy = float(accuracy_score(logs["target"], logs["prediction"]))
        if baseline_path.exists():
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            ref_acc = float(baseline.get("test_accuracy", prod_accuracy))
            accuracy_drop = max(0.0, ref_acc - prod_accuracy)

    decision = decide_retraining(
        drift_share=float(drift_metrics.get("drift_share", 0.0)),
        dataset_drift=bool(drift_metrics.get("dataset_drift", False)),
        accuracy_drop=accuracy_drop,
        drift_share_threshold=float(MONITORING["evidently"]["drift_share_threshold"]),
        accuracy_drop_threshold=float(retrain_cfg["accuracy_drop_threshold"]),
        mode=str(retrain_cfg["mode"]),
    )
    decision["prod_accuracy"] = prod_accuracy
    decision["html_report"] = drift_metrics.get("html_report")

    skip = os.environ.get("SKIP_AUTO_RETRAIN", "false").lower() in {"1", "true", "yes"}
    if decision["action"] == "retrain_automatic" and not skip:
        from src.pipelines.training_pipeline import pipeline_entrainement

        pipeline_entrainement()
        decision["retrain_launched"] = True
    else:
        decision["retrain_launched"] = False
        if skip and decision["action"] == "retrain_automatic":
            decision["action"] = "retrain_skipped_by_env"

    flag_path = resolve_path(retrain_cfg["trigger_flag"])
    flag_path.parent.mkdir(parents=True, exist_ok=True)
    flag_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")

    metadata = {
        "action": str(decision.get("action")),
        "should_retrain": bool(decision.get("should_retrain")),
        "retrain_launched": bool(decision.get("retrain_launched")),
        "drift_share": float(decision.get("drift_share") or 0.0),
        "n_reasons": len(decision.get("reasons") or []),
    }
    log_metadata(metadata=metadata)
    return decision
