"""CNN definition. Rescaling and augmentation live inside the model."""
from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers


def build_model(num_classes: int, img_size: int = 48, augment: bool = True) -> keras.Model:
    inputs = keras.Input(shape=(img_size, img_size, 3), dtype="uint8", name="image")
    x = layers.Rescaling(1.0 / 255)(inputs)

    if augment:
        # Active only during training. No horizontal flip: many signs are
        # direction-specific (turn left vs turn right).
        x = layers.RandomRotation(0.06)(x)
        x = layers.RandomZoom(0.12)(x)
        x = layers.RandomTranslation(0.08, 0.08)(x)
        x = layers.RandomContrast(0.15)(x)

    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = keras.Model(inputs, outputs, name="traffic_sign_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
