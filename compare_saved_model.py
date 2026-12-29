import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from app.preprocessing.dataset import load_datasets


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATHS = {
    "EfficientNet-B0": "saved_models/best_model.keras",
    "DenseNet121": "saved_models/comparison/densenet121.keras",
    "ResNet50": "saved_models/comparison/resnet50.keras"
}


# ============================================================
# LOAD TEST DATASET
# ============================================================

print("\nLoading test dataset...")

_, test_ds = load_datasets()

y_true = np.concatenate([
    labels.numpy().flatten()
    for _, labels in test_ds
]).astype(int)

print(f"Test images: {len(y_true)}")


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(model_name, model_path):

    print("\n" + "=" * 60)
    print(f"EVALUATING: {model_name}")
    print("=" * 60)

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found: {model_path}")
        return None

    # Load saved model without recompiling
    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # Generate predictions
    y_prob = model.predict(
        test_ds,
        verbose=1
    ).flatten()

    # Convert probabilities to binary predictions
    y_pred = (y_prob >= 0.5).astype(int)

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    auc = roc_auc_score(y_true, y_prob)

    # Display results
    print(f"\nAccuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"AUC Score : {auc:.4f}")

    print("\nClassification Report:\n")

    print(classification_report(
        y_true,
        y_pred,
        target_names=["NORMAL", "PNEUMONIA"],
        zero_division=0
    ))

    print("\nConfusion Matrix:\n")

    print(confusion_matrix(y_true, y_pred))

    results = {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "AUC": auc
    }

    del model
    tf.keras.backend.clear_session()

    return results


# ============================================================
# COMPARE ALL MODELS
# ============================================================

def main():

    results = []

    for model_name, model_path in MODEL_PATHS.items():

        result = evaluate_model(
            model_name,
            model_path
        )

        if result is not None:
            results.append(result)

    if not results:
        print("\nNo models were successfully evaluated.")
        return

    # Create comparison table
    comparison_df = pd.DataFrame(results)

    print("\n\n")
    print("=" * 85)
    print("FINAL MODEL COMPARISON")
    print("=" * 85)

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Save results
    os.makedirs("results", exist_ok=True)

    comparison_df.to_csv(
        "results/final_model_comparison.csv",
        index=False
    )

    print("\nComparison saved successfully:")
    print("results/final_model_comparison.csv")


if __name__ == "__main__":
    main()