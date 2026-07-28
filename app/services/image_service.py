import tensorflow as tf

from tensorflow.keras.applications.efficientnet import preprocess_input # type: ignore

from app.config import IMAGE_SIZE


class ImageService:

    @staticmethod
    def load_image(image_path):

        image = tf.keras.utils.load_img(
            image_path,
            target_size=IMAGE_SIZE
        )

        image = tf.keras.utils.img_to_array(image)

        image = preprocess_input(image)

        image = tf.expand_dims(image, axis=0)

        return image