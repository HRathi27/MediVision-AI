import os
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121, ResNet50
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from app.config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    LEARNING_RATE,
    DROPOUT_1,
    DROPOUT_2,
    EPOCHS
)

from app.preprocessing.dataset import load_datasets


# ============================================================
# MODEL BUILDERS
# ============================================================

def build_densenet121():

    base_model = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3)
    )

    base_model.trainable = False

    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))

    x = densenet_preprocess(inputs)
    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(DROPOUT_1)(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(DROPOUT_2)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall")
        ]
    )

    return model


def build_resnet50():

    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3)
    )

    base_model.trainable = False

    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))

    x = resnet_preprocess(inputs)
    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(DROPOUT_1)(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(DROPOUT_2)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall")
        ]
    )

    return model


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, test_ds, model_name):

    print("\n" + "=" * 60)
    print(f"Evaluation: {model_name}")
    print("=" * 60)

    y_true = []
    y_prob = []

    for images, labels in test_ds:

        probabilities = model.predict(
            images,
            verbose=0
        )

        y_true.extend(
            labels.numpy().astype(int).flatten()
        )

        y_prob.extend(
            probabilities.flatten()
        )

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    y_pred = (y_prob >= 0.5).astype(int)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred
    )

    recall = recall_score(
        y_true,
        y_pred
    )

    f1 = f1_score(
        y_true,
        y_pred
    )

    auc = roc_auc_score(
        y_true,
        y_prob
    )

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"AUC      : {auc:.4f}")

    print("\nClassification Report\n")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "NORMAL",
                "PNEUMONIA"
            ]
        )
    )

    print("Confusion Matrix\n")

    print(
        confusion_matrix(
            y_true,
            y_pred
        )
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "AUC": auc
    }


# ============================================================
# TRAINING
# ============================================================

def train_model(model, train_ds, model_name):

    print("\n" + "=" * 60)
    print(f"Training: {model_name}")
    print("=" * 60)

    model.fit(
        train_ds,
        epochs=EPOCHS,
        verbose=1
    )

    return model


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nLoading dataset...")

    train_ds, test_ds = load_datasets()

    print("\nDataset loaded successfully.")

    print(f"Training batches: {len(train_ds)}")
    print(f"Testing batches : {len(test_ds)}")

    os.makedirs(
        "saved_models/comparison",
        exist_ok=True
    )

    results = []

    # --------------------------------------------------------
    # DenseNet121
    # --------------------------------------------------------

    densenet_model = build_densenet121()

    densenet_model = train_model(
        densenet_model,
        train_ds,
        "DenseNet121"
    )

    densenet_model.save(
        "saved_models/comparison/densenet121.keras"
    )

    densenet_results = evaluate_model(
        densenet_model,
        test_ds,
        "DenseNet121"
    )

    results.append(
        densenet_results
    )

    # --------------------------------------------------------
    # Clear TensorFlow session
    # --------------------------------------------------------

    tf.keras.backend.clear_session()

    # --------------------------------------------------------
    # ResNet50
    # --------------------------------------------------------

    resnet_model = build_resnet50()

    resnet_model = train_model(
        resnet_model,
        train_ds,
        "ResNet50"
    )

    resnet_model.save(
        "saved_models/comparison/resnet50.keras"
    )

    resnet_results = evaluate_model(
        resnet_model,
        test_ds,
        "ResNet50"
    )

    results.append(
        resnet_results
    )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    print("\n\n")
    print("=" * 80)
    print("FINAL MODEL COMPARISON")
    print("=" * 80)

    print(
        f"{'Model':<18}"
        f"{'Accuracy':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'AUC':<12}"
    )

    print("-" * 80)

    # Existing EfficientNet-B0 result
    print(
        f"{'EfficientNet-B0':<18}"
        f"{0.9247:<12.4f}"
        f"{0.8943:<12.4f}"
        f"{0.9974:<12.4f}"
        f"{0.9430:<12.4f}"
        f"{0.9970:<12.4f}"
    )

    for result in results:

        print(
            f"{result['Model']:<18}"
            f"{result['Accuracy']:<12.4f}"
            f"{result['Precision']:<12.4f}"
            f"{result['Recall']:<12.4f}"
            f"{result['F1 Score']:<12.4f}"
            f"{result['AUC']:<12.4f}"
        )

    print("=" * 80)

    # --------------------------------------------------------
    # Save comparison results
    # --------------------------------------------------------

    import pandas as pd

    all_results = [
        {
            "Model": "EfficientNet-B0",
            "Accuracy": 0.9247,
            "Precision": 0.8943,
            "Recall": 0.9974,
            "F1 Score": 0.9430,
            "AUC": 0.9970
        }
    ]

    all_results.extend(results)

    comparison_df = pd.DataFrame(
        all_results
    )

    os.makedirs(
        "results",
        exist_ok=True
    )

    comparison_df.to_csv(
        "results/model_comparison.csv",
        index=False
    )

    print(
        "\nComparison saved to:"
        "\nresults/model_comparison.csv"
    )


if __name__ == "__main__":
    main()