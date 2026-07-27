import tensorflow as tf

from app.config import MODEL_SAVE_PATH

model = tf.keras.models.load_model(MODEL_SAVE_PATH)

base_model = model.get_layer("efficientnetb0")

print("Last 30 layers:\n")

for layer in base_model.layers[-30:]:
    print(layer.name, layer.__class__.__name__)