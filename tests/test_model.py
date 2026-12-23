import json

import pytest

from healthpredict.config import DEFAULT_METRICS_PATH, FEATURE_NAMES
from healthpredict.data import clean, load_dataset, load_raw
from healthpredict.model import DiabetesModel, risk_level
from healthpredict.train import train
from tests.conftest import HIGH_RISK, LOW_RISK


def test_dataset_is_deduplicated_and_zeros_are_missing():
    raw = load_raw()
    X, y = load_dataset()
    assert len(raw) > len(X)  # the CSV repeats patients
    assert not X.duplicated().any()
    assert (X[["Glucose", "BMI", "Insulin"]] == 0).sum().sum() == 0
    assert set(y.unique()) == {0, 1}


def test_clean_without_dedup_keeps_rows():
    raw = load_raw()
    assert len(clean(raw, deduplicate=False)) == len(raw)


def test_artifact_metadata(model):
    assert model.features == list(FEATURE_NAMES)
    assert model.name == "logistic_regression"
    assert 0 < model.threshold < 1


def test_probability_in_range_and_ordered(model):
    high = model.predict(HIGH_RISK)
    low = model.predict(LOW_RISK)
    assert 0 <= low.probability < high.probability <= 1
    assert high.at_risk and not low.at_risk


def test_missing_optional_values_are_imputed(model):
    p = model.predict({**HIGH_RISK, "Insulin": None, "SkinThickness": None})
    assert 0 <= p.probability <= 1
    imputed = {c["feature"] for c in p.contributions if c["imputed"]}
    assert imputed == {"Insulin", "SkinThickness"}


def test_contributions_explain_log_odds_exactly(model):
    """For logistic regression, intercept + sum(contributions) must equal the model's log-odds."""
    import math

    p = model.predict(HIGH_RISK)
    intercept = float(model.pipeline.named_steps["model"].intercept_[0])
    logit = intercept + sum(c["contribution"] for c in p.contributions)
    assert 1 / (1 + math.exp(-logit)) == pytest.approx(p.probability, abs=1e-3)


def test_glucose_is_a_top_driver_for_high_glucose(model):
    p = model.predict(HIGH_RISK)
    top = [c["feature"] for c in p.contributions[:3]]
    assert "Glucose" in top
    glucose = next(c for c in p.contributions if c["feature"] == "Glucose")
    assert glucose["direction"] == "increases"


def test_threshold_override(model):
    from healthpredict.config import DEFAULT_MODEL_PATH

    strict = DiabetesModel.load(DEFAULT_MODEL_PATH, threshold=0.99)
    assert not strict.predict(HIGH_RISK).at_risk


@pytest.mark.parametrize("p,t,expected", [(0.1, 0.3, "low"), (0.4, 0.3, "elevated"), (0.8, 0.3, "high")])
def test_risk_levels(p, t, expected):
    assert risk_level(p, t) == expected


def test_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        DiabetesModel.load(tmp_path / "nope.joblib")


def test_committed_metrics_are_real_and_sane():
    m = json.loads(DEFAULT_METRICS_PATH.read_text())
    lr = m["cv"]["logistic_regression"]
    assert 0.75 < lr["roc_auc"]["mean"] < 0.9
    assert m["dataset"]["rows_after_dedup"] < 1000
    assert {"logistic_regression", "random_forest", "gradient_boosting"} <= set(m["cv"])


def test_training_pipeline_end_to_end(tmp_path):
    model_path, metrics_path = tmp_path / "m.joblib", tmp_path / "metrics.json"
    metrics = train(model_path=model_path, metrics_path=metrics_path, n_repeats=1,
                    with_leakage_check=False)
    assert model_path.exists() and metrics_path.exists()
    assert metrics["cv"]["logistic_regression"]["roc_auc"]["mean"] > 0.75
    reloaded = DiabetesModel.load(model_path)
    assert 0 <= reloaded.predict(HIGH_RISK).probability <= 1


def test_training_is_reproducible(tmp_path):
    a = train(model_path=tmp_path / "a", metrics_path=tmp_path / "a.json", n_repeats=1,
              with_leakage_check=False)
    b = train(model_path=tmp_path / "b", metrics_path=tmp_path / "b.json", n_repeats=1,
              with_leakage_check=False)
    assert a["cv"] == b["cv"] and a["holdout"] == b["holdout"]
