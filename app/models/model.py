import tensorflow as tf
from tensorflow.keras import layers, models # type: ignore
from tensorflow.keras.applications import EfficientNetB0 # type: ignore
from tensorflow.keras.applications.efficientnet import preprocess_input # type: ignore

from app.config import (
    IMAGE_SIZE,
    LEARNING_RATE,
    DROPOUT_1,
    DROPOUT_2
)


def build_model():
    """
    Builds the MediVision AI image classification model
    using EfficientNetB0 Transfer Learning.
    """

    # -------------------------------
    # Load pretrained EfficientNetB0
    # -------------------------------
    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3)
    )

    # Freeze pretrained weights
    base_model.trainable = False

    # -------------------------------
    # Build Classification Head
    # -------------------------------
    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))

    x = preprocess_input(inputs)

    x = base_model(inputs, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(DROPOUT_1)(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(DROPOUT_2)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    model = models.Model(inputs, outputs)

    # -------------------------------
    # Compile
    # -------------------------------
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(),
            tf.keras.metrics.Recall()
        ]
    )

    return model