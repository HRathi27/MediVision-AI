from pathlib import Path

# ============================
# Training
# ============================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
SEED = 42

# ============================
# Model
# ============================

MODEL_NAME = "efficientnetb0"
DROPOUT_1 = 0.30
DROPOUT_2 = 0.20
NUM_CLASSES = 1

# ============================
# Saving
# ============================

MODEL_SAVE_DIR = Path("saved_models")
MODEL_SAVE_PATH = MODEL_SAVE_DIR / "best_model.keras"

# ============================
# Dataset
# ============================

CLASS_NAMES = [
    "NORMAL",
    "PNEUMONIA"
]
# ============================
# Dataset Paths
# ============================

DATASET_PATH = Path("Dataset") / "chest_xray"

TRAIN_PATH = DATASET_PATH / "train"
TEST_PATH = DATASET_PATH / "test"
VAL_PATH = DATASET_PATH / "val"