"""Shared constants and environment-driven settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "Healthcare-Diabetes.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "diabetes_model.joblib"
DEFAULT_METRICS_PATH = ROOT_DIR / "models" / "metrics.json"

TARGET = "Outcome"


@dataclass(frozen=True)
class FeatureSpec:
    """One model input: how it is shown in the UI and which values are accepted."""

    name: str
    label: str
    unit: str
    min_value: float
    max_value: float
    required: bool
    integer: bool = False
    help: str = ""


# Ranges are deliberately wider than the training data (so real users are not rejected)
# but narrow enough to catch typos such as a glucose of 1400 or a BMI of 2.
FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("Pregnancies", "Pregnancies", "count", 0, 20, True, integer=True,
                help="Number of times pregnant (0 if none)."),
    FeatureSpec("Glucose", "Glucose", "mg/dL", 40, 300, True,
                help="Plasma glucose 2 hours into an oral glucose tolerance test."),
    FeatureSpec("BloodPressure", "Blood pressure", "mm Hg", 30, 150, False,
                help="Diastolic blood pressure. Leave blank if unknown."),
    FeatureSpec("SkinThickness", "Skin thickness", "mm", 5, 100, False,
                help="Triceps skinfold thickness. Leave blank if unknown."),
    FeatureSpec("Insulin", "Insulin", "µU/mL", 10, 900, False,
                help="2-hour serum insulin. Leave blank if unknown."),
    FeatureSpec("BMI", "BMI", "kg/m²", 10, 80, True,
                help="Body mass index: weight in kg / (height in m)²."),
    FeatureSpec("DiabetesPedigreeFunction", "Diabetes pedigree", "score", 0.05, 2.5, False,
                help="Family-history score (typical range 0.1–1.5). Leave blank if unknown."),
    FeatureSpec("Age", "Age", "years", 18, 120, True, integer=True,
                help="Age in years."),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
FEATURES_BY_NAME = {f.name: f for f in FEATURES}

# In the raw Pima data a 0 in these columns means "not measured", not a real reading.
ZERO_MEANS_MISSING: tuple[str, ...] = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")


@dataclass(frozen=True)
class Settings:
    model_path: Path
    metrics_path: Path
    model_s3_uri: str | None
    risk_threshold: float | None
    log_level: str

    @classmethod
    def from_env(cls) -> Settings:
        raw = os.getenv("RISK_THRESHOLD")
        threshold = float(raw) if raw else None  # None = use the threshold saved in the artifact
        if threshold is not None and not 0.0 < threshold < 1.0:
            raise ValueError("RISK_THRESHOLD must be between 0 and 1")
        return cls(
            model_path=Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))),
            metrics_path=Path(os.getenv("METRICS_PATH", str(DEFAULT_METRICS_PATH))),
            model_s3_uri=os.getenv("MODEL_S3_URI") or None,
            risk_threshold=threshold,
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )
