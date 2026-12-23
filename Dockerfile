# syntax=docker/dockerfile:1

# ---- build stage: install deps and train the model with the exact library versions shipped ----
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt requirements-aws.txt ./
# docker build --build-arg INSTALL_AWS=true .  -> adds boto3 for MODEL_S3_URI
ARG INSTALL_AWS=false
RUN pip install -r requirements.txt && \
    if [ "$INSTALL_AWS" = "true" ]; then pip install -r requirements-aws.txt; fi
COPY healthpredict ./healthpredict
COPY data ./data
# Retraining here guarantees the pickle matches the image's scikit-learn version.
# The pipeline is seeded, so the metrics match the committed models/metrics.json.
RUN python -m healthpredict.train --skip-leakage-check
# Bundled test suites of numpy/scipy/pandas/sklearn are ~100 MB and never used at runtime.
RUN find /opt/venv -depth -type d \( -name tests -o -name __pycache__ \) -exec rm -rf {} +

# ---- runtime stage: no dataset, no build tools, non-root user ----
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH" PORT=8000
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser
COPY --from=build /opt/venv /opt/venv
COPY healthpredict ./healthpredict
COPY wsgi.py gunicorn.conf.py ./
COPY --from=build /app/models ./models
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=2)"
CMD ["gunicorn", "--config", "gunicorn.conf.py", "wsgi:app"]
