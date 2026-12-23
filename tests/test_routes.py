from pathlib import Path
from unittest.mock import MagicMock

from healthpredict.config import Settings
from healthpredict.storage import download_model, parse_s3_uri
from healthpredict.web import create_app
from tests.conftest import HIGH_RISK, LOW_RISK


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json["status"] == "ok" and r.json["model_loaded"] is True


def test_health_degraded_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    app = create_app(Settings.from_env())
    c = app.test_client()
    assert c.get("/health").status_code == 503
    r = c.post("/api/v1/predict", json=HIGH_RISK)
    assert r.status_code == 503 and r.json["error"] == "model_unavailable"
    assert c.get("/").status_code == 200  # UI still renders


def test_index_renders_form(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    for field in HIGH_RISK:
        assert f'name="{field}"' in html
    assert "Content-Security-Policy" in r.headers


def test_api_predict(client):
    r = client.post("/api/v1/predict", json=HIGH_RISK)
    assert r.status_code == 200
    body = r.json
    assert 0 <= body["probability"] <= 1
    assert body["risk_level"] in {"low", "elevated", "high"}
    assert len(body["top_features"]) == 3
    assert {"feature", "contribution", "direction"} <= set(body["top_features"][0])


def test_api_low_vs_high(client):
    high = client.post("/api/v1/predict", json=HIGH_RISK).json
    low = client.post("/api/v1/predict", json=LOW_RISK).json
    assert high["probability"] > low["probability"]
    assert high["at_risk"] and not low["at_risk"]


def test_api_validation_errors(client):
    r = client.post("/api/v1/predict", json={**HIGH_RISK, "Glucose": 5000, "Age": "old"})
    assert r.status_code == 400
    assert r.json["error"] == "validation_failed"
    assert set(r.json["fields"]) == {"Glucose", "Age"}


def test_api_rejects_non_json(client):
    r = client.post("/api/v1/predict", data="Glucose=100", content_type="text/plain")
    assert r.status_code == 400 and r.json["error"] == "invalid_json"


def test_api_rejects_malformed_json(client):
    r = client.post("/api/v1/predict", data="{bad", content_type="application/json")
    assert r.status_code == 400


def test_api_rejects_json_array(client):
    r = client.post("/api/v1/predict", json=[1, 2, 3])
    assert r.status_code == 400 and "_body" in r.json["fields"]


def test_payload_too_large(client):
    r = client.post("/api/v1/predict", data="x" * 20000, content_type="application/json")
    assert r.status_code == 413


def test_legacy_json_predict_route(client):
    r = client.post("/predict", json=HIGH_RISK)
    assert r.status_code == 200 and "probability" in r.json


def test_form_predict_full_page(client):
    r = client.post("/predict", data={k: str(v) for k, v in LOW_RISK.items()})
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "What drove this estimate" in html and "<html" in html


def test_form_predict_fragment_with_errors(client):
    r = client.post("/predict", data={"Glucose": "abc"}, headers={"X-Requested-With": "fetch"})
    assert r.status_code == 400
    html = r.get_data(as_text=True)
    assert "<html" not in html and "field-errors" in html and "Glucose must be a number" in html


def test_form_values_are_escaped(client):
    r = client.post("/predict", data={"Glucose": "<script>alert(1)</script>"})
    assert "<script>alert(1)</script>" not in r.get_data(as_text=True)


def test_model_info(client):
    r = client.get("/api/v1/model")
    assert r.status_code == 200
    assert r.json["loaded"] and len(r.json["features"]) == 8
    assert "cv" in r.json["metrics"]


def test_unknown_api_route_json_404(client):
    r = client.get("/api/v1/nope")
    assert r.status_code == 404 and r.json["error"] == "not_found"


def test_method_not_allowed(client):
    assert client.get("/api/v1/predict").status_code == 405


def test_parse_s3_uri():
    assert parse_s3_uri("s3://bucket/models/m.joblib") == ("bucket", "models/m.joblib")
    for bad in ["http://x/y", "s3://bucket", "s3:///key"]:
        try:
            parse_s3_uri(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_download_model_uses_client(tmp_path):
    client = MagicMock()
    client.download_file.side_effect = lambda b, k, dest: Path(dest).write_bytes(b"data")
    dest = download_model("s3://bkt/key.joblib", tmp_path / "m" / "model.joblib", client=client)
    client.download_file.assert_called_once()
    assert dest.read_bytes() == b"data"
