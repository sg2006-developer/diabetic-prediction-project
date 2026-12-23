"""Reproducible training pipeline.

    python -m healthpredict.train              # train, compare models, save artifact + metrics
    python -m healthpredict.train --model random_forest

Steps:
1. Load the CSV, drop duplicate patients, turn impossible zeros into NaN.
2. Stratified 80/20 split (fixed seed). The 20% hold-out set is not touched until step 4.
3. Repeated stratified 5-fold cross-validation (5 folds x 3 repeats) on the 80% for every
   candidate model: ROC-AUC, F1, precision, recall, accuracy.
4. Fit the chosen model on the 80% and score it once on the hold-out set.
5. Refit the chosen model on all de-duplicated rows and save it with its metadata.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    DEFAULT_DATA_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_NAMES,
)
from .data import load_dataset

SEED = 42
SCORING = ("roc_auc", "f1", "precision", "recall", "accuracy")


def candidate_models() -> dict[str, Pipeline]:
    """Every candidate is a full Pipeline, so imputation/scaling is learned inside each CV fold."""
    return {
        "logistic_regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        # Same model, but errors on the minority (diabetic) class cost more: higher recall,
        # lower precision. Useful for a screening tool where a missed case is the worse error.
        "logistic_regression_balanced": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=1)),
        ]),
        "gradient_boosting": Pipeline([
            # HistGradientBoosting handles NaN natively, so no imputer.
            ("model", HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED)),
        ]),
    }


def cross_validate_models(models, X, y, n_splits=5, n_repeats=3) -> dict[str, dict]:
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    results = {}
    for name, pipe in models.items():
        scores = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=1)
        results[name] = {
            metric: {
                "mean": round(float(np.mean(scores[f"test_{metric}"])), 4),
                "std": round(float(np.std(scores[f"test_{metric}"])), 4),
            }
            for metric in SCORING
        }
    return results


def holdout_scores(pipe, X_test, y_test, threshold=0.5) -> dict:
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": threshold,
    }


def tune_threshold(pipe, X_train, y_train) -> float:
    """Pick the probability cut-off that maximises F1 on out-of-fold predictions (train split only).

    The probability we show the user stays the model's real estimate; only the yes/no label moves.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.20, 0.71, 0.01), 2)
    f1s = [f1_score(y_train, (oof >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def leakage_check(data_path) -> dict:
    """CV score of the same LR model on the raw (duplicated) CSV, to show why we de-duplicate."""
    X_raw, y_raw = load_dataset(data_path, deduplicate=False)
    lr = candidate_models()["logistic_regression"]
    rf = candidate_models()["random_forest"]
    raw = cross_validate_models({"logistic_regression": lr, "random_forest": rf}, X_raw, y_raw,
                                n_repeats=1)
    return {
        "rows": int(len(X_raw)),
        "note": "Scores on the raw CSV with duplicates (same patient can be in train and test). "
                "Inflated; do not report these as model performance.",
        "cv": {k: {m: v[m]["mean"] for m in ("roc_auc", "f1", "accuracy")} for k, v in raw.items()},
    }


def train(data_path=DEFAULT_DATA_PATH, model_path=DEFAULT_MODEL_PATH,
          metrics_path=DEFAULT_METRICS_PATH, model_name="logistic_regression",
          n_repeats=3, with_leakage_check=True) -> dict:
    X, y = load_dataset(data_path)
    models = candidate_models()
    if model_name not in models:
        raise ValueError(f"Unknown model {model_name!r}; choose from {sorted(models)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    cv_results = cross_validate_models(models, X_train, y_train, n_repeats=n_repeats)
    best_by_cv = max(cv_results, key=lambda k: cv_results[k]["roc_auc"]["mean"])

    holdout = {}
    fitted_models = {}
    for name, pipe in models.items():
        fitted_models[name] = clone(pipe).fit(X_train, y_train)
        holdout[name] = holdout_scores(fitted_models[name], X_test, y_test)

    threshold = tune_threshold(models[model_name], X_train, y_train)
    holdout_tuned = holdout_scores(fitted_models[model_name], X_test, y_test, threshold)

    final = clone(models[model_name]).fit(X, y)

    metrics = {
        "dataset": {
            "source": Path(data_path).name,
            "rows_after_dedup": int(len(X)),
            "positive_rate": round(float(y.mean()), 4),
            "train_rows": int(len(X_train)),
            "holdout_rows": int(len(X_test)),
            "missing_values_after_cleaning": {k: int(v) for k, v in X.isna().sum().items() if v},
        },
        "cv_protocol": f"RepeatedStratifiedKFold(n_splits=5, n_repeats={n_repeats}) on the 80% train split",
        "cv": cv_results,
        "holdout": holdout,
        "deployed_threshold": threshold,
        "threshold_protocol": "max F1 on 5-fold out-of-fold predictions of the train split",
        "holdout_deployed_model_at_threshold": holdout_tuned,
        "best_model_by_cv_roc_auc": best_by_cv,
        "deployed_model": model_name,
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if with_leakage_check:
        metrics["leakage_check_raw_csv"] = leakage_check(data_path)

    artifact = {
        "pipeline": final,
        "model_name": model_name,
        "features": list(FEATURE_NAMES),
        "sklearn_version": sklearn.__version__,
        "trained_at": metrics["trained_at"],
        "training_rows": int(len(X)),
        "feature_medians": {k: float(v) for k, v in X.median().items()},
        "threshold": threshold,
        "holdout": holdout_tuned,
        "cv_roc_auc": cv_results[model_name]["roc_auc"],
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path, compress=3)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def _print_table(metrics: dict) -> None:
    print(f"\nRows after de-duplication: {metrics['dataset']['rows_after_dedup']}")
    print(f"{'model':<30}{'CV ROC-AUC':>14}{'CV F1':>14}{'hold-out AUC':>14}{'hold-out F1':>13}")
    for name, cv in metrics["cv"].items():
        ho = metrics["holdout"][name]
        print(f"{name:<30}{cv['roc_auc']['mean']:>8.3f}±{cv['roc_auc']['std']:.3f}"
              f"{cv['f1']['mean']:>8.3f}±{cv['f1']['std']:.3f}{ho['roc_auc']:>14.3f}{ho['f1']:>13.3f}")
    t = metrics["holdout_deployed_model_at_threshold"]
    print(f"Deployed threshold {metrics['deployed_threshold']}: hold-out F1 {t['f1']:.3f}, "
          f"recall {t['recall']:.3f}, precision {t['precision']:.3f}")
    print(f"Best by CV ROC-AUC: {metrics['best_model_by_cv_roc_auc']}; "
          f"deployed: {metrics['deployed_model']}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--model-out", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--metrics-out", default=str(DEFAULT_METRICS_PATH))
    parser.add_argument("--model", default="logistic_regression", choices=sorted(candidate_models()))
    parser.add_argument("--repeats", type=int, default=3, help="CV repeats (default 3)")
    parser.add_argument("--skip-leakage-check", action="store_true")
    args = parser.parse_args(argv)
    metrics = train(args.data, args.model_out, args.metrics_out, args.model,
                    n_repeats=args.repeats, with_leakage_check=not args.skip_leakage_check)
    _print_table(metrics)
    print(f"Saved model to {args.model_out} and metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
