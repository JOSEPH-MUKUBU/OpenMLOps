"""Télécharge CIFAR-10, le versionne avec DVC et le pousse vers MinIO."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("OPENMLOPS_ROOT", "/app"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import TRAINING, ensure_dir  # noqa: E402


def main() -> None:
    os.chdir(ROOT)
    dataset_cfg = TRAINING["dataset"]
    raw_dir = ensure_dir(dataset_cfg["raw_dir"])
    images_path = raw_dir / dataset_cfg["images_file"]
    labels_path = raw_dir / dataset_cfg["labels_file"]

    if not images_path.exists() or not labels_path.exists():
        print("[data] Téléchargement de CIFAR-10...", flush=True)
        from src.cifar10_loader import save_raw_cifar10

        images, _labels = save_raw_cifar10(images_path, labels_path)
        print(f"[data] Enregistré {images.shape} → {images_path}", flush=True)
    else:
        images = np.load(images_path)
        print(f"[data] Dataset déjà présent {images.shape}", flush=True)

    subprocess.run(["dvc", "add", str(raw_dir)], cwd=str(ROOT), check=False)
    push = subprocess.run(["dvc", "push", "-r", "minio"], cwd=str(ROOT), check=False)
    if push.returncode == 0:
        print("[data] Push DVC vers MinIO réussi.", flush=True)
    else:
        print("[data] Push DVC non bloquant (MinIO/DVC à vérifier).", flush=True)


if __name__ == "__main__":
    main()
