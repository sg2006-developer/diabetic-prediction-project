"""Flask application factory: HTML UI, JSON API and health check."""

from __future__ import annotations

import json
import logging
import time

from flask import Flask, jsonify, render_template, request

from . import __version__
from .config import FEATURES, Settings
from .model import DiabetesModel
from .storage import download_model
from .validation import validate_input

log = logging.getLogger("healthpredict")


def _load_metrics(settings: Settings) -> dict:
    try:
        return json.loads(settings.metrics_path.read_text())
    except (OSError, ValueError):
        return {}


def _load_model(settings: Settings) -> DiabetesModel | None:
    try:
        if settings.model_s3_uri and not settings.model_path.exists():
            download_model(settings.model_s3_uri, settings.model_path)
        return DiabetesModel.load(settings.model_path, settings.risk_threshold)
    except Exception:  # the app still starts; /health reports 503 and predictions fail cleanly
        log.exception("Could not load model")
        return None


def create_app(settings: Settings | None = None, model: DiabetesModel | None = None) -> Flask:
    settings = settings or Settings.from_env()
    logging.basicConfig(level=settings.log_level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # inputs are 8 numbers; reject huge bodies
    app.extensions["model"] = model if model is not None else _load_model(settings)
    app.extensions["metrics"] = _load_metrics(settings)

    def get_model() -> DiabetesModel | None:
        return app.extensions["model"]

    def summary() -> dict:
        m = app.extensions["metrics"]
        name = m.get("deployed_model")
        if not name:
            return {}
        return {
            "model": name.replace("_", " "),
            "cv_auc": m["cv"][name]["roc_auc"]["mean"],
            "cv_auc_std": m["cv"][name]["roc_auc"]["std"],
            "holdout": m.get("holdout_deployed_model_at_threshold", {}),
            "rows": m["dataset"]["rows_after_dedup"],
        }

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:")
        return resp

    def run_prediction(data):
        """Shared by the form and the API. Returns (status, payload, validation)."""
        result = validate_input(data)
        if not result.ok:
            return 400, {"error": "validation_failed", "fields": result.errors}, result
        model = get_model()
        if model is None:
            return 503, {"error": "model_unavailable"}, result
        started = time.perf_counter()
        prediction = model.predict(result.values)
        # Log the outcome only, never the patient's measurements.
        log.info("prediction risk_level=%s latency_ms=%.1f", prediction.risk_level,
                 (time.perf_counter() - started) * 1000)
        payload = prediction.to_dict()
        payload["warnings"] = result.warnings
        payload["model"] = {"name": model.name, "trained_at": model.trained_at}
        return 200, payload, result

    @app.get("/")
    def index():
        return render_template("index.html", features=FEATURES, values={}, errors={},
                               result=None, summary=summary())

    @app.post("/predict")
    def predict_form():
        # Kept for old clients: the original app posted JSON to /predict.
        if request.is_json:
            return predict_api()
        data = {f.name: request.form.get(f.name, "") for f in FEATURES}
        status, payload, _ = run_prediction(data)
        errors = payload.get("fields", {}) if status == 400 else {}
        if status == 503:
            errors = {"_body": "The model is not available right now. Please try again later."}
        ctx = dict(features=FEATURES, values=data, errors=errors,
                   result=payload if status == 200 else None, summary=summary())
        if request.headers.get("X-Requested-With") == "fetch":
            return render_template("_result.html", **ctx), status
        return render_template("index.html", **ctx), status

    @app.post("/api/v1/predict")
    def predict_api():
        data = request.get_json(silent=True)
        if data is None:
            return jsonify(error="invalid_json",
                           message="Send a JSON object with Content-Type: application/json."), 400
        status, payload, _ = run_prediction(data)
        return jsonify(payload), status

    @app.get("/api/v1/model")
    def model_info():
        model = get_model()
        return jsonify(
            loaded=model is not None,
            name=model.name if model else None,
            threshold=model.threshold if model else None,
            trained_at=model.trained_at if model else None,
            features=[{"name": f.name, "label": f.label, "unit": f.unit, "min": f.min_value,
                       "max": f.max_value, "required": f.required} for f in FEATURES],
            metrics=app.extensions["metrics"],
        )

    @app.get("/health")
    def health():
        model = get_model()
        body = {"status": "ok" if model else "degraded", "model_loaded": model is not None,
                "version": __version__}
        return jsonify(body), 200 if model else 503

    def wants_json() -> bool:
        return request.path.startswith("/api/") or request.is_json

    @app.errorhandler(404)
    def not_found(_e):
        if wants_json():
            return jsonify(error="not_found"), 404
        return render_template("index.html", features=FEATURES, values={},
                               errors={"_body": "Page not found."}, result=None,
                               summary=summary()), 404

    @app.errorhandler(405)
    def method_not_allowed(_e):
        return jsonify(error="method_not_allowed"), 405

    @app.errorhandler(413)
    def too_large(_e):
        return jsonify(error="payload_too_large"), 413

    @app.errorhandler(500)
    def server_error(_e):
        log.exception("Unhandled error")
        return jsonify(error="internal_error"), 500

    return app
