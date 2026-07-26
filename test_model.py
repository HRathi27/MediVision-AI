import tensorflow as tf

model = tf.keras.models.load_model("saved_models/best_model.keras")

print("Model loaded successfully!")
model.summary()