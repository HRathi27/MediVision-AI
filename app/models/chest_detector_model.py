
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam


IMAGE_SIZE = (224, 224)


def build_chest_detector():

    # Load pretrained EfficientNetB0
    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3)
    )

    # Freeze pretrained layers initially
    base_model.trainable = False

    # Build classification head
    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))

    x = base_model(inputs, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.3)(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(0.2)(x)

    # 0 = CHEST, 1 = NON_CHEST
    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="Chest_Xray_Detector"
    )

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),

        loss="binary_crossentropy",

        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    return model
