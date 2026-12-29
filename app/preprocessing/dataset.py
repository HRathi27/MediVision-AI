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
    Load train and test datasets.
    No validation split is used.
    """

    train_dataset = tf.keras.utils.image_dataset_from_directory(
        TRAIN_PATH,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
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
    test_dataset = test_dataset.prefetch(AUTOTUNE)

    return (
        train_dataset,
        test_dataset,
    )


if __name__ == "__main__":

    train_ds, test_ds = load_datasets()

    print("\nDataset Loaded Successfully\n")

    print(f"Training batches   : {len(train_ds)}")
    
    print(f"Testing batches    : {len(test_ds)}")