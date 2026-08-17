"""Téléchargement CIFAR-10 résilient (SSL Docker / proxy)."""
from __future__ import annotations

import pickle
import ssl
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

CIFAR_URLS = (
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "http://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
)


def _unverified_ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[cifar10] Téléchargement {url}", flush=True)
    try:
        urllib.request.urlretrieve(url, dest)
        return
    except Exception as exc:
        print(f"[cifar10] SSL/HTTP standard KO ({exc}), retry sans vérification.", flush=True)
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=_unverified_ssl_context())
    )
    urllib.request.install_opener(opener)
    urllib.request.urlretrieve(url, dest)


def _unpickle_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        payload = pickle.load(handle, encoding="bytes")
    data = np.asarray(payload[b"data"], dtype=np.uint8)
    labels = np.asarray(payload[b"labels"], dtype=np.uint8)
    images = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, labels


def _load_from_tarball(archive: Path) -> tuple[np.ndarray, np.ndarray]:
    extract_root = archive.parent
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(extract_root)
    batches_dir = extract_root / "cifar-10-batches-py"
    if not batches_dir.exists():
        matches = list(extract_root.rglob("data_batch_1"))
        if not matches:
            raise FileNotFoundError("Archives CIFAR-10 introuvables après extraction")
        batches_dir = matches[0].parent

    parts_x, parts_y = [], []
    for index in range(1, 6):
        images, labels = _unpickle_batch(batches_dir / f"data_batch_{index}")
        parts_x.append(images)
        parts_y.append(labels)
    x_test, y_test = _unpickle_batch(batches_dir / "test_batch")
    images = np.concatenate(parts_x + [x_test], axis=0)
    labels = np.concatenate(parts_y + [y_test], axis=0)
    return images.astype(np.uint8), labels.astype(np.uint8)


def load_cifar10() -> tuple[np.ndarray, np.ndarray]:
    """Charge les 60 000 images (train Keras + test) en uint8."""
    ssl._create_default_https_context = _unverified_ssl_context
    try:
        from tensorflow.keras.datasets import cifar10

        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        images = np.concatenate([x_train, x_test], axis=0).astype(np.uint8)
        labels = np.concatenate([y_train, y_test], axis=0).reshape(-1).astype(np.uint8)
        print(f"[cifar10] Chargé via Keras {images.shape}", flush=True)
        return images, labels
    except Exception as exc:
        print(f"[cifar10] Keras.load_data a échoué: {exc}", flush=True)

    cache = Path.home() / ".keras" / "datasets"
    archive = cache / "cifar-10-python.tar.gz"
    last_error: Exception | None = None
    if not archive.exists() or archive.stat().st_size < 1_000_000:
        for url in CIFAR_URLS:
            try:
                _download(url, archive)
                break
            except Exception as exc:  # pragma: no cover
                last_error = exc
                print(f"[cifar10] Échec {url}: {exc}", flush=True)
        else:
            raise RuntimeError(f"Impossible de télécharger CIFAR-10: {last_error}")

    images, labels = _load_from_tarball(archive)
    print(f"[cifar10] Chargé depuis l'archive {images.shape}", flush=True)
    return images, labels


def save_raw_cifar10(images_path: Path, labels_path: Path) -> tuple[np.ndarray, np.ndarray]:
    images, labels = load_cifar10()
    images_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(images_path, images)
    np.save(labels_path, labels)
    return images, labels
