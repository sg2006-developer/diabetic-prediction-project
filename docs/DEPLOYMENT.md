# Deployment

The app is one stateless container: `gunicorn wsgi:app` serving Flask, with the trained model loaded
once at start-up. Anything that runs a Docker image works. Below: **AWS EC2** (with an optional
**S3**-hosted model artifact) and **Render**.

Health check for every platform: `GET /health` returns `200 {"status":"ok"}` when the model is
loaded and `503 {"status":"degraded"}` when it is not.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8000` (container) | Port gunicorn binds to. Render sets this for you. |
| `WEB_CONCURRENCY` | `2` | gunicorn worker processes. ~1 per vCPU is a good start. |
| `GUNICORN_THREADS` | `2` | Threads per worker. |
| `LOG_LEVEL` | `INFO` | Python / gunicorn log level. |
| `MODEL_PATH` | `models/diabetes_model.joblib` | Where the artifact is loaded from. |
| `METRICS_PATH` | `models/metrics.json` | Metrics shown in the footer and `/api/v1/model`. |
| `MODEL_S3_URI` | empty | `s3://bucket/key`. Downloaded to `MODEL_PATH` at start-up **only if that file does not exist**. Needs boto3 (`--build-arg INSTALL_AWS=true`). |
| `RISK_THRESHOLD` | empty | Override the decision threshold saved in the artifact (0–1). |

## AWS EC2

1. **Launch an instance.** Ubuntu 24.04 or Amazon Linux 2023, `t3.small` is plenty (`t3.micro`
   works but the image build is slow; build in CI or locally and push to ECR if you use a micro).
2. **Security group.** Inbound: SSH (22) from your IP only, HTTP (80) from anywhere (443 too if you add TLS).
3. **Install Docker.**
   ```bash
   # Ubuntu
   sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 git
   sudo usermod -aG docker $USER && newgrp docker
   # Amazon Linux 2023
   sudo dnf install -y docker git && sudo systemctl enable --now docker && sudo usermod -aG docker ec2-user
   ```
4. **Build and run.**
   ```bash
   git clone https://github.com/sg2006-developer/diabetic-prediction-project.git
   cd diabetic-prediction-project
   docker build -t smart-health-prediction .
   docker run -d --name shp --restart unless-stopped -p 80:8000 smart-health-prediction
   curl localhost/health
   ```
   `--restart unless-stopped` brings the container back after a reboot. Or use `PORT=80 docker compose up -d --build`.
5. **TLS (optional).** Put Nginx or Caddy in front, point a domain at the instance's Elastic IP,
   and let Caddy/Certbot issue a Let's Encrypt certificate. Or use an Application Load Balancer with an ACM certificate.

### Optional: keep the model artifact in S3

Useful when you retrain without rebuilding the image, or run several instances from one artifact.

1. Upload the artifact (train locally first with `make train`):
   ```bash
   aws s3 cp models/diabetes_model.joblib s3://YOUR-BUCKET/diabetes/diabetes_model.joblib
   aws s3 cp models/metrics.json s3://YOUR-BUCKET/diabetes/metrics.json   # for your records
   ```
   Keep the bucket private (Block Public Access on). Turn on versioning so you can roll back a bad model.
2. Give the instance read access with an **IAM role** (instance profile), not access keys:
   ```json
   {
     "Version": "2012-10-17",
     "Statement": [{
       "Effect": "Allow",
       "Action": "s3:GetObject",
       "Resource": "arn:aws:s3:::YOUR-BUCKET/diabetes/*"
     }]
   }
   ```
3. Build with boto3 and point `MODEL_PATH` at a path that is not baked into the image, so the app downloads it:
   ```bash
   docker build --build-arg INSTALL_AWS=true -t smart-health-prediction .
   docker run -d --name shp --restart unless-stopped -p 80:8000 \
     -e MODEL_S3_URI=s3://YOUR-BUCKET/diabetes/diabetes_model.joblib \
     -e MODEL_PATH=/tmp/model/diabetes_model.joblib \
     -e AWS_DEFAULT_REGION=YOUR-REGION \
     smart-health-prediction
   ```
   The download writes to a `.part` file and renames it, so a half-downloaded file is never loaded.
   If the download fails the app still starts and `/health` returns 503, so a load balancer will
   not send it traffic.

   The artifact must be trained with the same scikit-learn version the image installs
   (`requirements.txt` pins it). The app logs a warning if the versions differ.

## Render

1. Push the repo to GitHub.
2. In Render: **New → Blueprint**, pick the repo. `render.yaml` creates a Docker web service with
   `healthCheckPath: /health`.
   Or **New → Web Service → Docker** and set the health check path to `/health` yourself.
3. Render injects `PORT`; `gunicorn.conf.py` reads it. No other variables are required.

Free instances sleep after inactivity, so the first request after a pause takes a few seconds.

## Pre-flight checklist

- `make test` passes and `docker build` succeeds.
- `curl -X POST $URL/api/v1/predict -H 'Content-Type: application/json' -d '{"Pregnancies":2,"Glucose":148,"BMI":33.6,"Age":50}'` returns a probability.
- Logs contain only risk levels and latency, never the submitted measurements.
