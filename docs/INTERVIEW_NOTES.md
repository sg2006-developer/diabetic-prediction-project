# Interview notes: Smart Health Prediction Platform

## 30-second pitch

"I built a Flask web app and JSON API that estimates a patient's diabetes risk from eight routine
measurements. The model is a logistic-regression pipeline trained on the Pima Indians dataset. While
building the training pipeline I found that the CSV I was using has 2,768 rows but only 778 unique
patients, so naive splits leak; after de-duplicating, I compared four models with repeated stratified
cross-validation. Logistic regression won with ROC-AUC 0.835, and I tuned the decision threshold to
catch 80% of diabetic patients on a held-out set. The app shows the probability and the top
measurements that drove it, validates every input on the server, and ships as a Docker image with
gunicorn, a health check, CI and deployment guides for EC2/S3 and Render."

## Architecture walkthrough

1. **Training (offline)** – `healthpredict/train.py`. Load CSV → drop duplicate patients → zeros in
   glucose/BP/skin/insulin/BMI become NaN → stratified 80/20 split → repeated stratified 5-fold CV of 4
   candidate pipelines → fit on 80%, score hold-out → tune threshold on out-of-fold predictions → refit on
   all 778 rows → save `joblib` artifact (pipeline + feature list + threshold + medians + sklearn version) and `metrics.json`.
2. **Serving (online)** – `wsgi.py` → `create_app()` loads the artifact once (gunicorn `preload_app`, so
   workers share it). Optionally downloads it from S3 first.
3. **Request** – `/predict` (form) and `/api/v1/predict` (JSON) both call `validate_input()` then
   `DiabetesModel.predict()`. The form response is rendered by one Jinja partial used both for full-page
   POSTs (no JS) and for in-place updates (fetch).
4. **Ops** – `/health` (200/503), JSON error handlers, security headers, size limit, structured log
   lines without patient data, multi-stage Docker image, CI that lints, retrains, tests, builds and smoke-tests the image.

## Key design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| De-duplicate before splitting | Same patient in train and test inflates scores (RF: 0.997 vs 0.820 AUC) | 72% fewer rows; more variance in metrics |
| Treat 0 as missing + median imputation inside the Pipeline | 0 mm Hg BP or 0 BMI is physically impossible; imputer learned per fold, so no leakage | Median is crude; doesn't model why data is missing |
| Logistic regression over RF/boosting | Best CV ROC-AUC (0.835), exact per-patient explanations, tiny artifact, fast | Can't learn interactions; may matter on bigger data |
| Threshold 0.29 instead of 0.5 | Recall 0.55 → 0.80 on hold-out; a missed case is worse than a false alarm in screening | More false positives (precision 0.58) |
| Tune threshold on out-of-fold train predictions | Keeps the hold-out set untouched for an honest final score | Slightly less data for tuning |
| Keep the probability, only move the label | Users see the model's real estimate | Two numbers to explain (probability vs cut-off) |
| Optional fields can be blank | Few people know their insulin or skinfold | Imputed values reduce accuracy; we tell the user |
| Validation ranges wider than training data | Don't reject real patients; still catch typos (glucose 1400) | Out-of-distribution inputs still get a prediction (we warn for age < 21) |
| Retrain in the Docker build | Pickle always matches the image's scikit-learn version | Build takes ~1 minute longer; relies on the seed for identical metrics |
| One rendering path (server partial) for JS and no-JS | No duplicated result markup in JS; works with JS disabled | Slightly larger responses than JSON |
| App starts without a model | A bad deploy shows 503 on `/health` instead of crash-looping | Must monitor `/health` |

## Metrics (measured, from `models/metrics.json`)

Data: 778 unique patients, 35% positive. Hold-out: 156 patients.

- Logistic regression, repeated 5-fold CV on the train split: **ROC-AUC 0.835 ± 0.038**, F1 0.622 ± 0.067 (t = 0.5).
- Hold-out: ROC-AUC **0.815**. At the tuned threshold 0.29: **recall 0.80, precision 0.58, F1 0.67, accuracy 0.72**.
- Comparison (CV ROC-AUC): balanced LR 0.835, random forest 0.820, gradient boosting 0.788.
- Leakage check on the raw CSV: random forest CV ROC-AUC 0.997 (meaningless), LR 0.840.
- 67 automated tests.

## Likely interview questions

**Why logistic regression and not XGBoost / a neural net?**
On 778 rows with 8 features, LR had the best cross-validated ROC-AUC. Boosting scored 0.788 in CV.
LR also gives exact per-patient explanations and trains in milliseconds. More complex models need
more data to beat it.

**Why ROC-AUC and F1, not accuracy?**
Classes are 35/65. A model that always says "not diabetic" gets 65% accuracy. ROC-AUC measures ranking
quality independent of threshold; F1/recall measure how well we catch positive cases at the chosen threshold.

**How did you find the duplicate problem?**
I checked `df.duplicated()` while building the pipeline: 1,990 of 2,768 rows are exact copies. Then I
measured the effect: random forest jumps to 0.997 AUC on the raw file because it memorises copies.

**How did you pick the threshold?**
Out-of-fold predictions on the training split, grid 0.20–0.70, pick max F1. Then I scored the hold-out once at
that threshold. I didn't tune on the hold-out, because then its score would be optimistic.

**How are the "top contributing features" computed?**
LR log-odds = intercept + Σ coef × standardised value, so each term is that feature's exact contribution
relative to an average patient. There's a test that checks the contributions add up to the model's output.

**What does validation cover?**
Required fields, numeric parsing, finite numbers, ranges, integers for counts, booleans and unknown fields
rejected, non-object JSON rejected, 16 KB body limit. All errors returned together, per field. The same function serves the form and the API.

**How is the model served in production?**
gunicorn with 2 workers × 2 threads, `preload_app` so the model loads once before forking. The Docker image is
multi-stage, runs as non-root, has a HEALTHCHECK against `/health`.

**How would you update the model without downtime?**
Upload a new artifact to a versioned S3 key, start new containers with `MODEL_S3_URI` pointing at it,
let the load balancer's `/health` check pass, then drain old ones. Roll back by pointing at the previous version.

**What about privacy?**
No database; nothing is stored. Logs include only risk level and latency. For real health data you'd need
HTTPS, access control, audit logs and compliance (e.g. HIPAA) review.

**Is the model biased?**
It was trained only on Pima women aged 21+, so it shouldn't be trusted for other groups. I warn for ages below 21;
a real product would need data from the target population and per-group evaluation.

## What I would improve next

- Check calibration (reliability curve, Brier score); calibrate if needed so "30%" means 30%.
- Confidence intervals for hold-out metrics (bootstrap) since 156 patients is small.
- Nested CV if I start tuning hyperparameters.
- SHAP for non-linear models; model registry in S3; rate limiting and API keys.
