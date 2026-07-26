import os
import tensorflow as tf
import matplotlib.pyplot as plt

from app.config import (
    EPOCHS,
    MODEL_SAVE_PATH,
)

from app.preprocessing.dataset import load_datasets
from app.models.model import build_model


class Trainer:

    def __init__(self):

        self.train_ds, self.val_ds, self.test_ds = load_datasets()

        self.model = build_model()

        self.history = None

        os.makedirs("saved_models", exist_ok=True)
        os.makedirs("logs", exist_ok=True)



    def get_callbacks(self):

        return [

            tf.keras.callbacks.ModelCheckpoint(
                filepath=MODEL_SAVE_PATH,
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1
            ),

            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True
            ),

            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.2,
                patience=2,
                verbose=1
            ),

            tf.keras.callbacks.TensorBoard(
                log_dir="logs"
            )

        ]

    def train(self):

        

        self.history = self.model.fit(

            self.train_ds,

            validation_data=self.val_ds,

            epochs=EPOCHS,

            callbacks=self.get_callbacks()

        )

        return self.history

    def plot_history(self):

        history = self.history.history

        plt.figure(figsize=(12,5))

        plt.subplot(1,2,1)
        plt.plot(history["accuracy"], label="Train")
        plt.plot(history["val_accuracy"], label="Validation")
        plt.title("Accuracy")
        plt.legend()

        plt.subplot(1,2,2)
        plt.plot(history["loss"], label="Train")
        plt.plot(history["val_loss"], label="Validation")
        plt.title("Loss")
        plt.legend()

        plt.tight_layout()
        os.makedirs("results", exist_ok=True)

        plt.savefig(
         "results/training_history.png",
          dpi=300,
          bbox_inches="tight")
        plt.show()