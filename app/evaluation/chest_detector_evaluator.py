
import os
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from app.preprocessing.chest_detector_dataset import (
    load_chest_detector_datasets
)


MODEL_PATH = "saved_models/chest_detector.keras"
RESULTS_PATH = "results/chest_detector"

CLASS_NAMES = ["CHEST", "NON_CHEST"]


class ChestDetectorEvaluator:

    def __init__(self):

        # Load datasets
        _, _, self.test_ds = load_chest_detector_datasets()

        # Load trained model
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        self.model = tf.keras.models.load_model(MODEL_PATH)

        os.makedirs(RESULTS_PATH, exist_ok=True)

    def evaluate(self):

        print("\nLoading test labels...")

        y_true = np.concatenate([
            labels.numpy().ravel()
            for _, labels in self.test_ds
        ]).astype(int)

        print("Generating predictions...")

        start_time = time.perf_counter()

        predictions = self.model.predict(
            self.test_ds,
            verbose=1
        ).ravel()
        
        # Diagnostic: inspect prediction score distributions

        chest_scores = predictions[y_true == 0]
        non_chest_scores = predictions[y_true == 1]

        print("\n========== PREDICTION SCORE ANALYSIS ==========")

        print("\nCHEST scores:")
        print("Minimum:", np.min(chest_scores))
        print("Maximum:", np.max(chest_scores))
        print("Mean:", np.mean(chest_scores))
        print("95th percentile:", np.percentile(chest_scores, 95))

        print("\nNON_CHEST scores:")
        print("Minimum:", np.min(non_chest_scores))
        print("Maximum:", np.max(non_chest_scores))
        print("Mean:", np.mean(non_chest_scores))
        print("5th percentile:", np.percentile(non_chest_scores, 5))


        total_time = time.perf_counter() - start_time

        # Binary threshold
        y_pred = (predictions >= 0.5).astype(int)

        # Evaluation metrics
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

        auc = roc_auc_score(y_true, predictions)

        avg_inference_time = total_time / len(y_true)

        # Confusion matrix
        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        print("\n========== CHEST DETECTOR RESULTS ==========")

        print(f"Accuracy          : {accuracy:.4f}")
        print(f"Precision         : {precision:.4f}")
        print(f"Recall            : {recall:.4f}")
        print(f"F1 Score          : {f1:.4f}")
        print(f"ROC-AUC           : {auc:.4f}")

        print(
            f"Avg inference time: "
            f"{avg_inference_time * 1000:.2f} ms/image"
        )

        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")

        report = classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0
        )

        print(report)

        # Save confusion matrix
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=CLASS_NAMES
        )

        disp.plot(cmap="Blues", values_format="d")

        plt.title("Chest Detector Confusion Matrix")
        plt.tight_layout()

        plt.savefig(
            os.path.join(RESULTS_PATH, "confusion_matrix.png"),
            dpi=300
        )

        plt.close()

        # Save metrics
        metrics = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC-AUC": auc,
            "Average Inference Time (ms)": avg_inference_time * 1000
        }

        with open(
            os.path.join(RESULTS_PATH, "metrics.txt"),
            "w"
        ) as file:

            for name, value in metrics.items():
                file.write(f"{name}: {value:.4f}\n")

            file.write("\nConfusion Matrix:\n")
            file.write(str(cm))
            file.write("\n\nClassification Report:\n")
            file.write(report)

        print("\nEvaluation results saved in:", RESULTS_PATH)

        return metrics


if __name__ == "__main__":

    evaluator = ChestDetectorEvaluator()
    evaluator.evaluate()
