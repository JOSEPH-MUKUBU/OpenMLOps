from src.drift_utils import decide_retraining, extract_drift_metrics


def test_maintain_when_no_drift():
    decision = decide_retraining(
        drift_share=0.1,
        dataset_drift=False,
        accuracy_drop=0.01,
        drift_share_threshold=0.5,
        accuracy_drop_threshold=0.05,
        mode="automatic",
    )
    assert decision["action"] == "maintain"
    assert decision["should_retrain"] is False


def test_automatic_retrain_on_data_drift():
    decision = decide_retraining(
        drift_share=0.8,
        dataset_drift=True,
        accuracy_drop=None,
        mode="automatic",
    )
    assert decision["action"] == "retrain_automatic"
    assert "data_drift" in decision["reasons"][0]


def test_semi_automatic_pending_on_concept_drift():
    decision = decide_retraining(
        drift_share=0.0,
        dataset_drift=False,
        accuracy_drop=0.12,
        accuracy_drop_threshold=0.05,
        mode="semi-automatic",
    )
    assert decision["action"] == "retrain_pending_approval"
    assert any("concept_drift" in r for r in decision["reasons"])


def test_extract_drift_metrics_from_evidently_dict():
    payload = {
        "metrics": [
            {
                "result": {
                    "share_of_drifted_columns": 0.625,
                    "dataset_drift": True,
                }
            }
        ]
    }
    share, drifted = extract_drift_metrics(payload)
    assert share == 0.625
    assert drifted is True
