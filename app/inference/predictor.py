import tensorflow as tf

from app.config import MODEL_SAVE_PATH
from app.inference.preprocessing import preprocess_image


class Predictor:

    def __init__(self):

        self.model = tf.keras.models.load_model(
            MODEL_SAVE_PATH
        )

    def predict(self, image_path):

        image = preprocess_image(image_path)

        probability = self.model.predict(
            image,
            verbose=0
        )[0][0]

        if probability >= 0.5:

            prediction = "PNEUMONIA"

        else:

            prediction = "NORMAL"

        confidence = max(
            probability,
            1 - probability
        ) * 100

        return prediction, confidence