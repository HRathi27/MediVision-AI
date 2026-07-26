import tensorflow as tf

from app.config import IMAGE_SIZE


def preprocess_image(image_path):
    """
    Load and preprocess a single X-ray image.
    """

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image = tf.keras.utils.img_to_array(image)

    image = tf.expand_dims(image, axis=0)

    return image