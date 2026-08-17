#!/bin/sh
set -eu

echo "[minio-init] Attente de MinIO..."
i=0
until mc alias set local http://minio:9000 "${MINIO_ROOT_USER}" "${MINIO_ROOT_PASSWORD}"; do
  i=$((i + 1))
  if [ "$i" -ge 30 ]; then
    echo "[minio-init] Impossible de joindre MinIO."
    exit 1
  fi
  echo "[minio-init] retry $i/30..."
  sleep 2
done

echo "[minio-init] Création des buckets..."
mc mb --ignore-existing "local/${DVC_BUCKET}"
mc mb --ignore-existing "local/${MLFLOW_BUCKET}"
mc mb --ignore-existing "local/${MONITORING_BUCKET}"
mc anonymous set download "local/${MLFLOW_BUCKET}" || true

echo "[minio-init] Buckets disponibles :"
mc ls local
echo "[minio-init] Terminé."
