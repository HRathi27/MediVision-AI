import os

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
)

from app.preprocessing.dataset import load_datasets
from app.config import MODEL_SAVE_PATH


class Evaluator:

    def __init__(self):

        _, _, self.test_ds = load_datasets()

        self.model = tf.keras.models.load_model(MODEL_SAVE_PATH)

    def evaluate(self):

        os.makedirs("results", exist_ok=True)

        y_true = []
        y_pred = []
        y_prob = []

        for images, labels in self.test_ds:

            probabilities = self.model.predict(images, verbose=0)

            predictions = (probabilities > 0.5).astype(int)

            y_true.extend(labels.numpy().astype(int).flatten())
            y_pred.extend(predictions.flatten())
            y_prob.extend(probabilities.flatten())

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)

        print("\n========== Evaluation ==========\n")

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")

        report = classification_report(
            y_true,
            y_pred,
            target_names=["NORMAL", "PNEUMONIA"]
        )

        print("\nClassification Report\n")
        print(report)

        cm = confusion_matrix(y_true, y_pred)

        print("\nConfusion Matrix\n")
        print(cm)

        # -----------------------------
        # Save Metrics CSV
        # -----------------------------
        metrics = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],
            "Value": [
                accuracy,
                precision,
                recall,
                f1
            ]
        })

        metrics.to_csv(
            "results/metrics.csv",
            index=False
        )

        # -----------------------------
        # Save Evaluation Report
        # -----------------------------
        with open(
            "results/evaluation_report.txt",
            "w"
        ) as file:

            file.write("Evaluation Metrics\n")
            file.write("===================\n\n")
            file.write(f"Accuracy : {accuracy:.4f}\n")
            file.write(f"Precision: {precision:.4f}\n")
            file.write(f"Recall   : {recall:.4f}\n")
            file.write(f"F1 Score : {f1:.4f}\n\n")

            file.write(report)
            file.write("\n\n")
            file.write(str(cm))

        # -----------------------------
        # Confusion Matrix Plot
        # -----------------------------
        plt.figure(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["NORMAL", "PNEUMONIA"],
            yticklabels=["NORMAL", "PNEUMONIA"]
        )

        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix")

        plt.tight_layout()

        plt.savefig(
            "results/confusion_matrix.png",
            dpi=300
        )

        plt.close()

        # -----------------------------
        # ROC Curve
        # -----------------------------
        fpr, tpr, _ = roc_curve(
            y_true,
            y_prob
        )

        roc_auc = auc(
            fpr,
            tpr
        )

        plt.figure(figsize=(6, 6))

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"AUC = {roc_auc:.4f}"
        )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--"
        )

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()

        plt.tight_layout()

        plt.savefig(
            "results/roc_curve.png",
            dpi=300
        )

        plt.close()

        print(f"\nAUC Score : {roc_auc:.4f}")

        print("\nResults saved successfully in the 'results' folder.")