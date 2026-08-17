"""Pipeline de monitoring ZenML — 4 étapes."""
from zenml import pipeline

from src.steps.collect_inference_data import collect_inference_data
from src.steps.run_evidently_report import run_evidently_report
from src.steps.stocker_monitoring_artifacts import stocker_monitoring_artifacts
from src.steps.trigger_decision import trigger_decision


@pipeline(enable_cache=False, name="monitoring_pipeline")
def monitoring_pipeline() -> None:
    inference_log_path, reference_path = collect_inference_data()
    html_report, drift_metrics = run_evidently_report(inference_log_path, reference_path)
    decision = trigger_decision(drift_metrics, inference_log_path)
    stocker_monitoring_artifacts(inference_log_path, html_report, decision)
