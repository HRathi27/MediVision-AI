from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "saved_models" / "chest_detector.keras"

IMAGE_SIZE = (224, 224)

# Selected from the detector's validation-set threshold analysis.
# Model output is the probability/score for class 1 = NON_CHEST.
CHEST_DETECTOR_THRESHOLD = 0.9999999600646888


class ChestDetectorPredictor:
    """Reject non-chest images before running pneumonia classification."""

    def __init__(self):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Chest detector model not found: {MODEL_PATH}"
            )

        self.model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

    @staticmethod
    def preprocess_image(image_path):
        image_bytes = tf.io.read_file(str(image_path))

        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False
        )
        image.set_shape([None, None, 3])

        # Match chest_detector_dataset.py:
        # RGB, resize to 224x224, float32, pixel range 0-255.
        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32)
        image = tf.expand_dims(image, axis=0)

        return image

    def predict(self, image_path):
        image = self.preprocess_image(image_path)

        output = self.model.predict(image, verbose=0)
        non_chest_score = float(np.asarray(output).reshape(-1)[0])

        # Label mapping: CHEST=0, NON_CHEST=1.
        is_non_chest = non_chest_score >= CHEST_DETECTOR_THRESHOLD

        return not is_non_chest
