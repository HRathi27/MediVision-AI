import tensorflow as tf

from app.config import IMAGE_SIZE
from tensorflow.keras.applications.efficientnet import preprocess_input # type:ignore


def preprocess_image(image_path):
    """
    Load and preprocess an image for prediction.
    """

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image = tf.keras.utils.img_to_array(image)

    image = tf.expand_dims(image, axis=0)

    return image