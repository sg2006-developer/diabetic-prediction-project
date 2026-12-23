"""Optional: fetch the model artifact from S3 at start-up (set MODEL_S3_URI=s3://bucket/key)."""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Not an S3 URI: {uri}")
    bucket, _, key = uri[5:].partition("/")
    if not bucket or not key:
        raise ValueError(f"S3 URI must look like s3://bucket/key, got {uri}")
    return bucket, key


def download_model(uri: str, dest: Path, client=None) -> Path:
    """Download the artifact. boto3 is only needed when this is used (pip install boto3)."""
    bucket, key = parse_s3_uri(uri)
    if client is None:
        import boto3  # optional dependency

        client = boto3.client("s3")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    client.download_file(bucket, key, str(tmp))
    tmp.replace(dest)  # atomic swap so a half-downloaded file is never loaded
    log.info("Downloaded model from %s to %s", uri, dest)
    return dest
