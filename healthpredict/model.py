"""Loading the trained artifact and turning inputs into an explained prediction."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import FEATURES_BY_NAME

log = logging.getLogger(__name__)


@dataclass
class Prediction:
    probability: float
    threshold: float
    at_risk: bool
    risk_level: str
    contributions: list[dict]

    def to_dict(self, top_k: int = 3) -> dict:
        return {
            "probability": round(self.probability, 4),
            "risk_percent": round(self.probability * 100, 1),
            "risk_level": self.risk_level,
            "prediction": "Higher risk of diabetes" if self.at_risk else "Lower risk of diabetes",
            "at_risk": self.at_risk,
            "threshold": self.threshold,
            "top_features": self.contributions[:top_k],
        }


def risk_level(probability: float, threshold: float) -> str:
    if probability < threshold:
        return "low"
    if probability < max(0.6, threshold):
        return "elevated"
    return "high"


class DiabetesModel:
    def __init__(self, artifact: dict, threshold: float | None = None):
        self.pipeline = artifact["pipeline"]
        self.features: list[str] = artifact["features"]
        self.name: str = artifact.get("model_name", "unknown")
        self.trained_at: str | None = artifact.get("trained_at")
        self.medians: dict[str, float] = artifact.get("feature_medians", {})
        self.metadata = {k: v for k, v in artifact.items() if k != "pipeline"}
        self.threshold = float(threshold if threshold is not None else artifact.get("threshold", 0.5))
        trained_with = artifact.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            log.warning("Model trained with scikit-learn %s but running %s; retrain to be safe.",
                        trained_with, sklearn.__version__)

    @classmethod
    def load(cls, path: Path | str, threshold: float | None = None) -> DiabetesModel:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {path}. Run `python -m healthpredict.train` first.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # version mismatch is logged above instead
            artifact = joblib.load(path)
        return cls(artifact, threshold)

    def _frame(self, values: dict[str, float | None]) -> pd.DataFrame:
        row = {f: (np.nan if values.get(f) is None else float(values[f])) for f in self.features}
        return pd.DataFrame([row], columns=self.features)

    def predict(self, values: dict[str, float | None]) -> Prediction:
        X = self._frame(values)
        probability = float(self.pipeline.predict_proba(X)[0, 1])
        return Prediction(
            probability=probability,
            threshold=self.threshold,
            at_risk=probability >= self.threshold,
            risk_level=risk_level(probability, self.threshold),
            contributions=self.explain(X, values),
        )

    def explain(self, X: pd.DataFrame, values: dict[str, float | None]) -> list[dict]:
        """Per-feature push on the prediction, sorted by size.

        For the logistic-regression pipeline this is exact: log-odds = intercept + sum(coef_i * z_i),
        where z_i is the standardised value. So coef_i * z_i is how much feature i moves this
        patient's log-odds away from an average patient. Positive = raises risk.
        For tree models we fall back to global feature importances (not patient-specific).
        """
        steps = dict(self.pipeline.named_steps)
        estimator = steps["model"]
        if hasattr(estimator, "coef_"):
            transformed = self.pipeline[:-1].transform(X)
            scores = np.asarray(estimator.coef_[0]) * np.asarray(transformed[0])
            method = "log_odds"
        elif hasattr(estimator, "feature_importances_"):
            scores = np.asarray(estimator.feature_importances_)
            method = "global_importance"
        else:
            return []
        out = []
        for name, score in zip(self.features, scores, strict=True):
            spec = FEATURES_BY_NAME[name]
            provided = values.get(name) is not None
            out.append({
                "feature": name,
                "label": spec.label,
                "value": values.get(name) if provided else self.medians.get(name),
                "imputed": not provided,
                "contribution": round(float(score), 4),
                "direction": "increases" if score > 0 else "decreases",
                "method": method,
            })
        out.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return out
