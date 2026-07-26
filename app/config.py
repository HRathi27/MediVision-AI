"""
==========================================
MediVision AI Configuration File
==========================================

This file stores all project-wide settings.

Whenever we need to change something
(e.g. image size, learning rate),
we only change it here.

Author: Harsh Rathi
"""

from pathlib import Path


# ====================================================
# Dataset Paths
# ====================================================

DATASET_PATH = Path("Dataset/chest_xray")

TRAIN_PATH = DATASET_PATH / "train"
TEST_PATH = DATASET_PATH / "test"
VALIDATION_PATH = DATASET_PATH / "val"


# ====================================================
# Image Settings
# ====================================================

IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
IMAGE_CHANNELS = 3

IMAGE_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)


# ====================================================
# Training Parameters
# ====================================================

BATCH_SIZE = 32

EPOCHS = 20

LEARNING_RATE = 0.0001

SEED = 42


# ====================================================
# Model Saving
# ====================================================

MODEL_SAVE_PATH = Path("saved_models")

MODEL_NAME = "pneumonia_detector.keras"


# ====================================================
# Class Names
# ====================================================

CLASS_NAMES = [
    "NORMAL",
    "PNEUMONIA"
]
MODEL_NAME = "efficientnetb0"

LEARNING_RATE = 1e-4

EPOCHS = 20

DROPOUT_1 = 0.30
DROPOUT_2 = 0.20

NUM_CLASSES = 1

MODEL_SAVE_PATH = "saved_models/best_model.keras"