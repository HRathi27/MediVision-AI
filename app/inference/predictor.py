import tensorflow as tf
from pathlib import Path

from app.config import MODEL_SAVE_PATH
from app.inference.preprocess import preprocess_image 


class Predictor:

    def __init__(self):

        self.model = tf.keras.models.load_model(
            MODEL_SAVE_PATH,
            compile=False
        )

    def predict(self, image_path):
        if not Path(image_path).exists():
            raise FileNotFoundError(
            f"Image not found: {image_path}")

        image = preprocess_image(image_path)

        probability = self.model.predict(
            image,
            verbose=0
        )[0][0]

        if probability >= 0.5:

            prediction = "PNEUMONIA"

            confidence = probability

        else:

            prediction = "NORMAL"

            confidence = 1 - probability

        return prediction, confidence