# Smart Health Prediction Platform

A Flask web app and JSON API that estimates diabetes risk from eight routine measurements with a
logistic-regression model, and shows which measurements drove the estimate.

<!-- CI badge: works once ci/github-actions-ci.yml is moved to .github/workflows/ci.yml (see "CI" below) -->
[![CI](https://github.com/sg2006-developer/diabetic-prediction-project/actions/workflows/ci.yml/badge.svg)](https://github.com/sg2006-developer/diabetic-prediction-project/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Flask](https://img.shields.io/badge/flask-3.1-lightgrey)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-orange)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)

![Result screen](docs/screenshots/result-high-risk.png)

| Validation errors | Mobile | Dark mode |
|---|---|---|
| ![](docs/screenshots/validation-errors.png) | ![](docs/screenshots/mobile-result.png) | ![](docs/screenshots/dark-mode.png) |

> For education only. This is not a medical device and does not give a diagnosis.

## Features

- **Risk probability, not just yes/no.** A ring gauge shows the estimated probability with a
  low / elevated / high band.
- **Explanations.** The top three measurements that pushed this patient's risk up or down, computed
  exactly from the logistic-regression coefficients.
- **Reproducible training pipeline.** One command compares four models with repeated stratified
  cross-validation, scores a held-out test set, tunes the decision threshold and saves the artifact
  and `models/metrics.json`.
- **Data-leakage fix.** The CSV has 2,768 rows but only 778 distinct patients. The pipeline
  de-duplicates before splitting (see [How it works](#how-it-works)).
- **Server-side validation** shared by the form and the API: required fields, plausible ranges,
  whole numbers for counts, NaN/Infinity/booleans rejected, unknown fields rejected, all errors
  returned at once. Optional fields can be left blank and are filled with the training median.
- **JSON API** (`/api/v1/predict`, `/api/v1/model`) and a **`/health`** endpoint.
- **Works without JavaScript.** The form does a normal POST; with JS it updates in place using the
  same server-rendered HTML. Responsive, keyboard accessible, dark mode.
- **Hardening:** request size limit (16 KB), Content-Security-Policy and other security headers,
  no patient values in logs, the app starts (and reports `503` on `/health`) even if the model fails to load.
- **Deployable:** multi-stage Docker image with gunicorn and a non-root user, docker-compose,
  GitHub Actions CI, Render blueprint, EC2 + S3 guide.

## Tech stack

Python 3.12 · Flask 3 · scikit-learn · pandas / NumPy · gunicorn · Docker · GitHub Actions · pytest · ruff ·
optional boto3 (S3)

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline: python -m healthpredict.train"]
        CSV[(data/Healthcare-Diabetes.csv)] --> Clean["clean<br/>dedupe, 0 → missing"]
        Clean --> CV["compare 4 models<br/>5-fold CV x 3"]
        CV --> Hold["hold-out test<br/>+ threshold tuning"]
        Hold --> Art[(models/diabetes_model.joblib<br/>models/metrics.json)]
    end
    Art -. optional .-> S3[(Amazon S3)]
    subgraph Online["Online: gunicorn wsgi:app"]
        Load[load model at start-up] --> Routes
        Routes["Flask routes<br/>/  /predict  /api/v1/predict<br/>/api/v1/model  /health"] --> Val[validation.py]
        Val --> Model["model.py<br/>predict_proba + explanations"]
    end
    Art --> Load
    S3 -. MODEL_S3_URI .-> Load
    Browser((Browser)) --> Routes
    Client((API client)) --> Routes
```

### Request flow

```mermaid
sequenceDiagram
    participant U as Browser / API client
    participant F as Flask route
    participant V as validate_input()
    participant M as DiabetesModel
    U->>F: POST /api/v1/predict {Glucose: 148, BMI: 33.6, ...}
    F->>V: raw values
    alt any field invalid
        V-->>F: errors per field
        F-->>U: 400 {"error":"validation_failed","fields":{...}}
    else valid
        V-->>F: floats (blank optional fields → None)
        F->>M: predict(values)
        M->>M: impute median → standardise → logistic regression
        M->>M: contribution_i = coef_i × z_i
        M-->>F: probability, risk band, top features
        F-->>U: 200 {"probability":0.52,"risk_level":"elevated","top_features":[...]}
    end
```

## Getting started

### Prerequisites

- Python 3.11+ (3.12 recommended), or just Docker
- `make` (optional, for the shortcuts)

### Local setup

```bash
git clone https://github.com/sg2006-developer/diabetic-prediction-project.git
cd diabetic-prediction-project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m healthpredict.train   # optional: a trained model is already committed in models/
python wsgi.py                  # dev server: http://127.0.0.1:5000
# or the production server:
gunicorn --config gunicorn.conf.py wsgi:app   # http://localhost:8000
```

With make: `make install`, `make train`, `make run`, `make test`, `make lint`.

### Environment variables

All optional. Copy `.env.example` for a template.

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `5000` dev / `8000` gunicorn | Port to listen on |
| `WEB_CONCURRENCY` | `2` | gunicorn workers |
| `LOG_LEVEL` | `INFO` | Log level |
| `MODEL_PATH` | `models/diabetes_model.joblib` | Model artifact |
| `METRICS_PATH` | `models/metrics.json` | Metrics file shown in the UI and API |
| `MODEL_S3_URI` | empty | `s3://bucket/key`, downloaded if `MODEL_PATH` does not exist (needs boto3) |
| `RISK_THRESHOLD` | from artifact (0.29) | Override the yes/no cut-off |

### Run with Docker

```bash
docker build -t smart-health-prediction .
docker run --rm -p 8000:8000 smart-health-prediction
# or
docker compose up --build
curl localhost:8000/health
```

The build stage retrains the (seeded) model so the pickle always matches the image's scikit-learn version.

### Run tests

```bash
pytest -q        # 67 tests: validation, model, training pipeline, routes
ruff check .
```

### CI

`ci/github-actions-ci.yml` runs ruff, retrains the model, runs pytest, then builds the Docker image and
smoke-tests `/health` and `/api/v1/predict`. It lives outside `.github/workflows/` only because the token
used to push this branch could not create workflow files. To turn it on:

```bash
mkdir -p .github/workflows && git mv ci/github-actions-ci.yml .github/workflows/ci.yml
git commit -m "Enable CI" && git push   # needs a token with the `workflow` scope (gh auth refresh -s workflow)
```

## Project structure

```
.
├── healthpredict/
│   ├── config.py        # feature specs (units, ranges, required), env settings
│   ├── data.py          # load CSV, de-duplicate, 0 → missing
│   ├── train.py         # training CLI: CV comparison, hold-out, threshold, artifact
│   ├── model.py         # DiabetesModel: load artifact, predict, explain
│   ├── validation.py    # server-side input validation
│   ├── storage.py       # optional S3 download of the artifact
│   ├── web.py           # Flask app factory and routes
│   ├── templates/       # index.html, _result.html (shared by full page and fetch)
│   └── static/          # style.css, app.js
├── data/Healthcare-Diabetes.csv
├── models/              # diabetes_model.joblib, metrics.json (generated, committed)
├── tests/               # pytest suites
├── scripts/screenshots.py
├── docs/                # DEPLOYMENT.md, INTERVIEW_NOTES.md, screenshots/
├── wsgi.py  gunicorn.conf.py  Dockerfile  docker-compose.yml  render.yaml  Makefile
└── ci/github-actions-ci.yml   # GitHub Actions workflow (move to .github/workflows/, see below)
```

## API reference

### `POST /api/v1/predict`

Body (JSON). `Pregnancies`, `Glucose`, `BMI` and `Age` are required; the rest may be omitted or `null`.

| Field | Unit | Allowed range |
|---|---|---|
| `Pregnancies` | count (whole number) | 0–20 |
| `Glucose` | mg/dL (2-h OGTT) | 40–300 |
| `BloodPressure` | mm Hg (diastolic) | 30–150 |
| `SkinThickness` | mm | 5–100 |
| `Insulin` | µU/mL | 10–900 |
| `BMI` | kg/m² | 10–80 |
| `DiabetesPedigreeFunction` | score | 0.05–2.5 |
| `Age` | years (whole number) | 18–120 |

```bash
curl -X POST localhost:8000/api/v1/predict -H 'Content-Type: application/json' \
  -d '{"Pregnancies":2,"Glucose":148,"BloodPressure":72,"BMI":33.6,"Age":50}'
```

```json
{
  "probability": 0.5155, "risk_percent": 51.6, "risk_level": "elevated",
  "prediction": "Higher risk of diabetes", "at_risk": true, "threshold": 0.29,
  "top_features": [
    {"feature": "Glucose", "label": "Glucose", "value": 148.0, "imputed": false,
     "contribution": 0.9155, "direction": "increases", "method": "log_odds"}
  ],
  "warnings": ["Not provided, filled with the training median: Skin thickness, Insulin, Diabetes pedigree."],
  "model": {"name": "logistic_regression", "trained_at": "..."}
}
```

(`top_features` has three entries; shortened here.)

Errors: `400 {"error":"validation_failed","fields":{"Glucose":"Glucose must be between 40 and 300 mg/dL."}}`,
`400 invalid_json`, `413 payload_too_large`, `503 model_unavailable`.

The original `POST /predict` with a JSON body still works and returns the same response.

### `GET /api/v1/model`
Model name, threshold, training time, feature specs and the full contents of `metrics.json`.

### `GET /health`
`200 {"status":"ok","model_loaded":true,"version":"2.0.0"}` or `503` with `"status":"degraded"`.

## How it works

**Data.** The Kaggle "Healthcare Diabetes" CSV
is an expanded copy of the Pima Indians Diabetes dataset (female patients of Pima heritage, aged 21+).
It has 2,768 rows but only **778 distinct patients**: most rows are exact copies. If you split the raw
file, copies of the same patient land in both train and test and the model is tested on rows it has
memorised. The pipeline drops duplicates first. The effect is large for flexible models: a random
forest scores ROC-AUC **0.997** in CV on the raw file versus **0.820** on de-duplicated data
(`leakage_check_raw_csv` in `metrics.json`).

In the raw data a `0` for glucose, blood pressure, skin thickness, insulin or BMI means "not measured".
These become missing values and are filled with the training median inside the model pipeline.

**Model.** `SimpleImputer(median) → StandardScaler → LogisticRegression`. Everything is in one
scikit-learn `Pipeline`, so imputation and scaling are learned inside each CV fold and saved with the model.

**Evaluation.** Stratified 80/20 split with a fixed seed. Model selection uses repeated stratified
5-fold CV (5 folds × 3 repeats) on the 80%; the 20% hold-out (156 patients) is scored once.

| Model | CV ROC-AUC | CV F1 (t=0.5) | Hold-out ROC-AUC | Hold-out F1 (t=0.5) |
|---|---|---|---|---|
| **Logistic regression** (deployed) | **0.835 ± 0.038** | 0.622 ± 0.067 | 0.815 | 0.571 |
| Logistic regression, class-balanced | 0.835 ± 0.039 | 0.674 ± 0.054 | 0.814 | 0.644 |
| Random forest | 0.820 ± 0.040 | 0.632 ± 0.063 | 0.820 | 0.648 |
| Gradient boosting (HistGB) | 0.788 ± 0.036 | 0.611 ± 0.071 | 0.821 | 0.617 |

Logistic regression has the best cross-validated ROC-AUC, and it is the easiest to explain, so it is deployed.
The hold-out set is small, so the hold-out differences between models (±0.01) are within noise.

**Threshold.** At 0.5 the model misses almost half the diabetic patients (recall 0.55), which is the
worse error for a screening tool. The pipeline picks the cut-off that maximises F1 on out-of-fold
predictions of the training split: **0.29**. On the hold-out set that gives
**recall 0.80, precision 0.58, F1 0.67, accuracy 0.72** (TP 44, FN 11, FP 32, TN 69). The probability
shown to the user is still the model's own estimate; only the yes/no label uses the threshold.

**Explanations.** Logistic regression computes
`log-odds = intercept + Σ coefᵢ × zᵢ`, where `zᵢ` is the standardised value. So `coefᵢ × zᵢ` is
exactly how far feature *i* moves this patient's log-odds away from an average training patient.
The UI shows the three largest. The standardised coefficients are: glucose 1.07, BMI 0.47,
pregnancies 0.39, pedigree 0.29, age 0.15, skin thickness 0.08, insulin −0.06, blood pressure −0.01.

**Retraining.** `python -m healthpredict.train` (about 10 s on a laptop) rewrites the artifact and
`metrics.json`. Use `--model random_forest` etc. to deploy another candidate (the explanation then
falls back to global feature importances).

## Deployment

See **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** for step-by-step guides:

- **AWS EC2** with Docker, plus an optional private **S3** bucket for the model artifact (IAM role, `MODEL_S3_URI`).
- **Render** via the `render.yaml` blueprint (Docker runtime, `/health` check).
- Any container host (Railway, Fly.io, ECS) works the same way: run the image, route traffic to `$PORT`.

## Limitations

- Small, narrow dataset: 778 Pima women aged 21+. It will not generalise reliably to men, children
  or other populations, and the UI warns for ages under 21.
- Insulin and skin thickness are missing for 48% and 29% of patients, so those features add little.
- ROC-AUC ≈ 0.82–0.84 is typical for this dataset; it is a screening aid, not a diagnosis.
- Probabilities have not been checked for calibration.
- Explanations are per-feature effects in log-odds; they do not capture interactions (the model has none).

## Future work

- Probability calibration check (reliability curve, Brier score) and `CalibratedClassifierCV` if needed.
- SHAP explanations if a tree model is deployed.
- Model registry/versioning in S3 with the metrics stored next to each artifact.
- Rate limiting and an API key for the public API.
- Batch prediction endpoint (CSV upload).
