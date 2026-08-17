"""Construction et compilation du CNN CIFAR-10."""
from __future__ import annotations

from typing import Any, Sequence

from tensorflow import keras
from tensorflow.keras import layers


def build_cnn(
    input_shape: tuple[int, int, int] = (32, 32, 3),
    num_classes: int = 10,
    conv_filters: Sequence[int] = (32, 64, 128),
    kernel_size: int = 3,
    dense_units: int = 256,
    dropout: float = 0.25,
) -> keras.Model:
    """CNN configurable (blocs Conv-Conv-Pool-Dropout + tête dense)."""
    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs
    for index, filters in enumerate(conv_filters):
        x = layers.Conv2D(
            filters,
            kernel_size,
            padding="same",
            activation="relu",
            name=f"conv{index + 1}a",
        )(x)
        x = layers.BatchNormalization(name=f"bn{index + 1}a")(x)
        x = layers.Conv2D(
            filters,
            kernel_size,
            padding="same",
            activation="relu",
            name=f"conv{index + 1}b",
        )(x)
        x = layers.BatchNormalization(name=f"bn{index + 1}b")(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool{index + 1}")(x)
        x = layers.Dropout(dropout, name=f"drop{index + 1}")(x)

    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(dense_units, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization(name="bn_fc")(x)
    x = layers.Dropout(min(0.5, dropout * 2), name="drop_fc")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="cifar10_cnn")


def compile_cnn(
    model: keras.Model,
    learning_rate: float = 1e-3,
    optimizer_name: str = "adam",
    loss: str = "categorical_crossentropy",
) -> keras.Model:
    if optimizer_name.lower() == "adam":
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name.lower() == "sgd":
        optimizer = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    else:
        optimizer = keras.optimizers.get(optimizer_name)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def model_from_config(cfg: dict[str, Any]) -> keras.Model:
    dataset = cfg["dataset"]
    model_cfg = cfg["model"]
    shape = tuple(dataset["image_shape"])
    model = build_cnn(
        input_shape=(int(shape[0]), int(shape[1]), int(shape[2])),
        num_classes=int(dataset["num_classes"]),
        conv_filters=tuple(model_cfg["conv_filters"]),
        kernel_size=int(model_cfg["kernel_size"]),
        dense_units=int(model_cfg["dense_units"]),
        dropout=float(model_cfg["dropout"]),
    )
    return compile_cnn(
        model,
        learning_rate=float(model_cfg["learning_rate"]),
        optimizer_name=str(model_cfg["optimizer"]),
        loss=str(model_cfg["loss"]),
    )
