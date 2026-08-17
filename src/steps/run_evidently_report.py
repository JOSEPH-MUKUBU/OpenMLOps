"""Étape 2 monitoring — run_evidently_report."""
import json
from typing import Annotated, Tuple

import pandas as pd
from zenml import log_metadata, step

from src.config import MONITORING, ensure_dir
from src.drift_utils import extract_drift_metrics


@step(enable_cache=False)
def run_evidently_report(
    inference_log_path: str,
    reference_features_path: str,
) -> Tuple[Annotated[str, "html_report"], Annotated[dict, "drift_metrics"]]:
    """Génère un rapport Evidently (data drift + concept drift si labels présents)."""
    ev_cfg = MONITORING["evidently"]
    report_dir = ensure_dir(ev_cfg["report_dir"])
    html_path = report_dir / ev_cfg["html_report"]
    json_path = report_dir / ev_cfg["json_report"]

    current = pd.read_parquet(inference_log_path)
    reference = pd.read_parquet(reference_features_path)
    drop_cols = [c for c in ("timestamp", "source") if c in current.columns]
    current_feat = current.drop(columns=drop_cols)
    # Alignement des colonnes
    cols = [c for c in reference.columns if c in current_feat.columns]
    current_feat = current_feat[cols]
    reference = reference[cols]

    from evidently.metric_preset import ClassificationPreset, DataDriftPreset
    from evidently.report import Report
    from evidently import ColumnMapping

    column_mapping = ColumnMapping()
    if "target" in cols and "prediction" in cols:
        column_mapping.target = "target"
        column_mapping.prediction = "prediction"
        metrics = [DataDriftPreset(), ClassificationPreset()]
    else:
        metrics = [DataDriftPreset()]

    report = Report(metrics=metrics)
    report.run(reference_data=reference, current_data=current_feat, column_mapping=column_mapping)
    report.save_html(str(html_path))
    payload = report.as_dict()
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    drift_share, dataset_drift = extract_drift_metrics(payload)
    summary = {
        "html_report": str(html_path),
        "json_report": str(json_path),
        "drift_share": drift_share,
        "dataset_drift": dataset_drift,
        "n_current": int(len(current_feat)),
        "n_reference": int(len(reference)),
    }
    log_metadata(metadata=summary)
    return str(html_path), summary
