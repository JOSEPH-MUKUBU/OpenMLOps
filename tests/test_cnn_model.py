import numpy as np
import pytest

pytest.importorskip("tensorflow")

from src.cnn_model import build_cnn, compile_cnn


def test_cnn_output_shape():
    model = compile_cnn(build_cnn())
    assert model.input_shape == (None, 32, 32, 3)
    assert model.output_shape == (None, 10)
    trainable = int(sum(int(np.prod(list(w.shape))) for w in model.trainable_weights))
    assert trainable > 10_000
