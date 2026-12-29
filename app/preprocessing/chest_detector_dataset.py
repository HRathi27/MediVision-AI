
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split

# Configuration
DATASET_PATH = Path("Dataset/chest_detector")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VALIDATION_SPLIT = 0.15

CLASS_NAMES = ["chest", "non_chest"]
CLASS_MAPPING = {"chest": 0, "non_chest": 1}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_image_paths(folder, label):

    paths = [
        str(path)
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    labels = [label] * len(paths)

    return paths, labels


def create_dataset(paths, labels, training=False):

    paths = tf.constant(paths)
    labels = tf.constant(labels, dtype=tf.int32)

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    def preprocess_image(path, label):

        image = tf.io.read_file(path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(
            image,
            IMAGE_SIZE
        )

        image = tf.cast(image, tf.float32)

        label = tf.expand_dims(
            tf.cast(label, tf.float32),
            axis=-1
        )

        return image, label

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    return dataset.prefetch(1)


def load_chest_detector_datasets():

    train_root = DATASET_PATH / "train"
    test_root = DATASET_PATH / "test"

    if not train_root.exists() or not test_root.exists():
        raise FileNotFoundError(
            "Chest detector train/test directories not found."
        )

    # Collect training images class by class
    all_train_paths = []
    all_train_labels = []

    for class_name in CLASS_NAMES:

        paths, labels = get_image_paths(
            train_root / class_name,
            CLASS_MAPPING[class_name]
        )

        if not paths:
            raise ValueError(
                f"No images found in {train_root / class_name}"
            )

        all_train_paths.extend(paths)
        all_train_labels.extend(labels)

    # Stratified train-validation split
    train_paths, val_paths, train_labels, val_labels = (
        train_test_split(
            all_train_paths,
            all_train_labels,
            test_size=VALIDATION_SPLIT,
            random_state=SEED,
            stratify=all_train_labels
        )
    )

    # Collect independent test images
    test_paths = []
    test_labels = []

    for class_name in CLASS_NAMES:

        paths, labels = get_image_paths(
            test_root / class_name,
            CLASS_MAPPING[class_name]
        )

        test_paths.extend(paths)
        test_labels.extend(labels)

    if not test_paths:
        raise ValueError("No test images found.")

    # Create datasets
    train_ds = create_dataset(
        train_paths,
        train_labels,
        training=True
    )

    val_ds = create_dataset(
        val_paths,
        val_labels,
        training=False
    )

    test_ds = create_dataset(
        test_paths,
        test_labels,
        training=False
    )

    # Print dataset distribution
    print("\n========== CHEST DETECTOR DATASET ==========")

    for name, labels in [
        ("TRAIN", train_labels),
        ("VALIDATION", val_labels),
        ("TEST", test_labels)
    ]:

        chest_count = sum(label == 0 for label in labels)
        non_chest_count = sum(label == 1 for label in labels)

        print(f"\n{name} DATASET")
        print("CHEST:", chest_count)
        print("NON_CHEST:", non_chest_count)
        print("TOTAL:", len(labels))

    print("\nClass mapping:", CLASS_MAPPING)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)

    return train_ds, val_ds, test_ds
