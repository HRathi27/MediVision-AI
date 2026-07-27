import tensorflow as tf

from app.config import MODEL_SAVE_PATH
from app.visualization.visualize import Visualizer


IMAGE_PATH = "Samples/person1946_bacteria_4874.jpeg"

model = tf.keras.models.load_model(
    MODEL_SAVE_PATH
)
for i, layer in enumerate(model.layers):
    print(i, layer.name, layer.__class__.__name__)

visualizer = Visualizer(model)

visualizer.visualize(IMAGE_PATH)