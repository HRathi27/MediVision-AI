import tensorflow as tf

from app.config import MODEL_SAVE_PATH


class ModelLoader:
    """
    Singleton model loader.
    Loads the trained model only once.
    """

    _model = None

    @classmethod
    def get_model(cls):

        if cls._model is None:

            print("Loading MediVision AI model...")

            cls._model = tf.keras.models.load_model(
                MODEL_SAVE_PATH
            )

            print("Model loaded successfully.")

        return cls._model