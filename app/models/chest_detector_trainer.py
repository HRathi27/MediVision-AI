
import os
import tensorflow as tf


from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    TensorBoard
)

from app.models.chest_detector_model import build_chest_detector
from app.preprocessing.chest_detector_dataset import (
    load_chest_detector_datasets
)


# Training configuration
EPOCHS = 20

MODEL_SAVE_PATH = "saved_models/chest_detector.keras"
LOG_DIR = "logs/chest_detector"


class ChestDetectorTrainer:

    def __init__(self):

        # Load datasets
        (
            self.train_ds,
            self.val_ds,
            self.test_ds
        ) = load_chest_detector_datasets()

        # Build model
        self.model = build_chest_detector()

        self.history = None

        # Create directories
        os.makedirs("saved_models", exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)

        # Class weights based on training distribution
        self.class_weights = {
            0: 0.9563,  # CHEST
            1: 1.0479   # NON_CHEST
        }

    def get_callbacks(self):

        return [

            ModelCheckpoint(
                filepath=MODEL_SAVE_PATH,
                monitor="val_loss",
                save_best_only=True,
                mode="min",
                verbose=1
            ),

            EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),

            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.2,
                patience=2,
                min_lr=1e-7,
                verbose=1
            ),

            TensorBoard(
                log_dir=LOG_DIR
            )
        ]

    def train(self):

        print("\n========== CHEST DETECTOR TRAINING ==========")

        print("Architecture: EfficientNetB0")
        print("Classes: CHEST / NON_CHEST")
        print("Epochs:", EPOCHS)
        print("Class weights:", self.class_weights)

        self.history = self.model.fit(

            self.train_ds,

            validation_data=self.val_ds,

            epochs=EPOCHS,

            class_weight=self.class_weights,

            callbacks=self.get_callbacks(),

            verbose=1
        )

        print("\nTraining completed.")
        print("Best model saved at:", MODEL_SAVE_PATH)

        return self.history

    def plot_history(self):

        if self.history is None:
            print("Train the model before plotting history.")
            return

        import matplotlib.pyplot as plt

        history = self.history.history

        os.makedirs("results/chest_detector", exist_ok=True)

        # Accuracy plot
        plt.figure(figsize=(8, 5))

        plt.plot(history["accuracy"], label="Training Accuracy")
        plt.plot(history["val_accuracy"], label="Validation Accuracy")

        plt.title("Chest Detector Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)

        plt.savefig(
            "results/chest_detector/accuracy.png",
            dpi=300
        )

        plt.close()

        # Loss plot
        plt.figure(figsize=(8, 5))

        plt.plot(history["loss"], label="Training Loss")
        plt.plot(history["val_loss"], label="Validation Loss")

        plt.title("Chest Detector Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)

        plt.savefig(
            "results/chest_detector/loss.png",
            dpi=300
        )

        plt.close()

        print("Training graphs saved in results/chest_detector/")


if __name__ == "__main__":

    trainer = ChestDetectorTrainer()

    trainer.train()

    trainer.plot_history()
