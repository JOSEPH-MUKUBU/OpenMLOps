"""Étape 1 — ingest_data : récupération CIFAR-10 via DVC / MinIO."""
import subprocess
from pathlib import Path
from typing import Annotated, Tuple

import numpy as np
from zenml import log_metadata, step

from src.cifar10_loader import save_raw_cifar10
from src.config import ROOT, TRAINING, ensure_dir


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _download_cifar10(images_path: Path, labels_path: Path) -> None:
    save_raw_cifar10(images_path, labels_path)


def _dvc_track_and_push(raw_dir: Path) -> None:
    _run(["dvc", "add", str(raw_dir)])
    _run(["dvc", "push", "-r", "minio"])


@step(enable_cache=False)
def ingest_data() -> Tuple[
    Annotated[np.ndarray, "images"],
    Annotated[np.ndarray, "labels"],
]:
    """Récupère CIFAR-10 versionné (DVC → MinIO) et vérifie l'intégrité basique."""
    dataset_cfg = TRAINING["dataset"]
    raw_dir = ensure_dir(dataset_cfg["raw_dir"])
    images_path = raw_dir / dataset_cfg["images_file"]
    labels_path = raw_dir / dataset_cfg["labels_file"]

    pull = _run(["dvc", "pull", "-r", "minio"])
    if not images_path.exists() or not labels_path.exists():
        _download_cifar10(images_path, labels_path)
        _dvc_track_and_push(raw_dir)

    images = np.load(images_path)
    labels = np.load(labels_path).reshape(-1)

    if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError(f"Intégrité images KO: shape={images.shape}")
    if len(images) != len(labels):
        raise ValueError("Intégrité KO: nombre d'images ≠ nombre de labels")

    log_metadata(
        metadata={
            "n_samples": int(len(images)),
            "image_shape": list(images.shape[1:]),
            "dvc_pull_ok": pull.returncode == 0,
            "source": str(images_path),
        }
    )
    return images, labels
