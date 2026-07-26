"""
===========================================
Dataset Loader
===========================================

Loads training, validation and testing
datasets using TensorFlow.

Author: Harsh Rathi
"""

import tensorflow as tf

from app.config import (
    TRAIN_PATH,
    TEST_PATH,
    IMAGE_SIZE,
    BATCH_SIZE,
    SEED,
)

AUTOTUNE = tf.data.AUTOTUNE


def load_datasets():
    """
    Load train, validation and test datasets.
    """

    train_dataset = tf.keras.utils.image_dataset_from_directory(
        TRAIN_PATH,
        validation_split=0.20,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
    )

    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        TRAIN_PATH,
        validation_split=0.20,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
    )

    test_dataset = tf.keras.utils.image_dataset_from_directory(
        TEST_PATH,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        label_mode="binary",
    )

    train_dataset = train_dataset.prefetch(AUTOTUNE)
    validation_dataset = validation_dataset.prefetch(AUTOTUNE)
    test_dataset = test_dataset.prefetch(AUTOTUNE)

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
    )


if __name__ == "__main__":

    train_ds, val_ds, test_ds = load_datasets()

    print("\nDataset Loaded Successfully\n")

    print(f"Training batches   : {len(train_ds)}")
    print(f"Validation batches : {len(val_ds)}")
    print(f"Testing batches    : {len(test_ds)}")