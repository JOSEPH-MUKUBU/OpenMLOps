import numpy as np
import pytest

from src.data_utils import (
    apply_simulated_drift,
    image_feature_frame,
    one_hot,
    preprocess_images,
    stratified_split,
    validate_dataset,
)


def _fake_cifar(n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)
    labels = rng.integers(0, 10, size=(n,), dtype=np.int64)
    return images, labels


def test_validate_dataset_ok():
    images, labels = _fake_cifar()
    report = validate_dataset(images, labels)
    assert report["valid"] is True
    assert report["n_samples"] == 200


def test_validate_dataset_rejects_wrong_shape():
    images = np.zeros((10, 28, 28, 3), dtype=np.uint8)
    labels = np.zeros((10,), dtype=np.int64)
    report = validate_dataset(images, labels)
    assert report["valid"] is False
    assert any("Dimensions" in err for err in report["errors"])


def test_validate_dataset_rejects_bad_labels():
    images, labels = _fake_cifar(20)
    labels[0] = 99
    report = validate_dataset(images, labels)
    assert report["valid"] is False


def test_stratified_split_ratios_and_reproducibility():
    images, labels = _fake_cifar(1000, seed=1)
    a = stratified_split(images, labels, seed=42)
    b = stratified_split(images, labels, seed=42)
    assert len(a["x_train"]) == len(b["x_train"]) == 700
    assert len(a["x_val"]) == 150
    assert len(a["x_test"]) == 150
    np.testing.assert_array_equal(a["y_test"], b["y_test"])


def test_preprocess_and_one_hot():
    images, labels = _fake_cifar(16)
    x = preprocess_images(images)
    y = one_hot(labels, 10)
    assert x.min() >= 0.0 and x.max() <= 1.0
    assert y.shape == (16, 10)
    assert np.allclose(y.sum(axis=1), 1.0)


def test_image_features_and_drift_change_brightness():
    images, labels = _fake_cifar(32)
    drifted = apply_simulated_drift(images, noise_std=5.0, brightness_shift=50.0, seed=3)
    ref = image_feature_frame(images, labels)
    cur = image_feature_frame(drifted, labels)
    assert list(ref.columns)[:3] == ["mean_r", "mean_g", "mean_b"]
    assert cur["brightness"].mean() > ref["brightness"].mean()
