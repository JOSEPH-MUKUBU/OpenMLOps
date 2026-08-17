"""Helpers MinIO / S3 pour DVC, MLflow et le monitoring."""
from __future__ import annotations

import os
from pathlib import Path

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError


def s3_client():
    endpoint = os.environ.get("MLFLOW_S3_ENDPOINT_URL") or os.environ.get(
        "MINIO_ENDPOINT", "http://minio:9000"
    )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def ensure_bucket(name: str) -> None:
    client = s3_client()
    try:
        client.head_bucket(Bucket=name)
    except ClientError:
        client.create_bucket(Bucket=name)


def upload_file(local_path: str | Path, bucket: str, key: str) -> str:
    ensure_bucket(bucket)
    client = s3_client()
    client.upload_file(str(local_path), bucket, key)
    return f"s3://{bucket}/{key}"


def download_file(bucket: str, key: str, local_path: str | Path) -> Path:
    path = Path(local_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s3_client().download_file(bucket, key, str(path))
    return path
