from pathlib import Path
import shutil
import json
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from app.inference.predictor import Predictor
from app.inference.preprocess import preprocess_image
from app.visualization.gradcam import GradCAM
from app.config import IMAGE_SIZE
# ==========================================
# Configuration
# ==========================================

DATASET_DIR = Path("external_test")

OUTPUT_DIR = Path("results/batch_test")

GRADCAM_DIR = OUTPUT_DIR / "gradcam"

FALSE_POSITIVE_DIR = OUTPUT_DIR / "false_positive"

FALSE_NEGATIVE_DIR = OUTPUT_DIR / "false_negative"

SAVE_GRADCAM_MODE = "errors"

COPY_WRONG_IMAGES = True

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GRADCAM_DIR.mkdir(exist_ok=True)

FALSE_POSITIVE_DIR.mkdir(exist_ok=True)

FALSE_NEGATIVE_DIR.mkdir(exist_ok=True)


start_time = time.time()

print("=" * 50)

print("Loading MediVision AI...")

predictor = Predictor()

gradcam = GradCAM(predictor.model)

print("Model loaded successfully.")

print("=" * 50)



# ==========================================
# Store evaluation results
# ==========================================

results = []

# ==========================================
# Process Dataset Folder
# ==========================================

def process_folder(folder_name, actual_label):

    folder = DATASET_DIR / folder_name

    images = sorted([
    f for f in folder.iterdir()
    if f.suffix.lower() in [
        ".jpg",
        ".jpeg",
        ".png"
    ]])

    print(f"\nProcessing {len(images)} images from '{folder_name}'...")

    for i, image_path in enumerate(images):

        prediction, confidence = predictor.predict(
            str(image_path)
        )

        is_correct = prediction == actual_label

        gradcam_file = ""

        generate_gradcam = False

        if SAVE_GRADCAM_MODE == "all":
            generate_gradcam = True

        elif SAVE_GRADCAM_MODE == "errors" and not is_correct:
            generate_gradcam = True

        elif SAVE_GRADCAM_MODE == "none":
            generate_gradcam = False
        # ----------------------------------------
        # Generate GradCAM
        # ----------------------------------------

        gradcam_file = ""

        if generate_gradcam:

            original_image = tf.keras.utils.load_img(
            image_path,
            target_size=IMAGE_SIZE
            )

            original_image = tf.keras.utils.img_to_array(
                original_image
            )

            original_image = original_image.astype(np.uint8)

            processed_image = preprocess_image(
                str(image_path)
            )

            heatmap = gradcam.compute_heatmap(
                processed_image
            )

            overlay = gradcam.overlay(
                original_image,
                heatmap
            )

            gradcam_file = GRADCAM_DIR / (
                image_path.stem + "_gradcam.png"
            )

            cv2.imwrite(
                str(gradcam_file),
                cv2.cvtColor(
                    overlay,
                    cv2.COLOR_RGB2BGR
                )
            )

        results.append({

            "filename": image_path.name,

            "actual": actual_label,

            "prediction": prediction,

            "confidence": round(confidence * 100, 2),

            "correct": is_correct,

            "gradcam": str(gradcam_file)
        })

        # ----------------------------------------
        # Save wrong predictions
        # ----------------------------------------

        if COPY_WRONG_IMAGES:

            if actual_label == "NORMAL" and prediction == "PNEUMONIA":

                shutil.copy2(
                    image_path,
                    FALSE_POSITIVE_DIR / image_path.name
                )

                if generate_gradcam:

                    shutil.copy2(
                        gradcam_file,
                        FALSE_POSITIVE_DIR / gradcam_file.name
                    )

            elif actual_label == "PNEUMONIA" and prediction == "NORMAL":

                shutil.copy2(
                    image_path,
                    FALSE_NEGATIVE_DIR / image_path.name
                )

                if generate_gradcam:

                    shutil.copy2(
                    gradcam_file,
                    FALSE_NEGATIVE_DIR / gradcam_file.name
                )

        
        print(
            f"[{i+1}/{len(images)}] "
            f"{image_path.name:<35}"
            f"{prediction:<12}"
            f"{confidence*100:6.2f}%"
        )
process_folder(
    "normal",
    "NORMAL"
)

process_folder(
    "pneumonia",
    "PNEUMONIA"
)

# ==========================================
# Save CSV Report
# ==========================================

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "report.csv"

df.to_csv(
    csv_path,
    index=False
)

print("\nCSV report saved to:")

print(csv_path)

# ==========================================
# Evaluation Metrics
# ==========================================

y_true = df["actual"]

y_pred = df["prediction"]

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    pos_label="PNEUMONIA"
)

recall = recall_score(
    y_true,
    y_pred,
    pos_label="PNEUMONIA"
)

f1 = f1_score(
    y_true,
    y_pred,
    pos_label="PNEUMONIA"
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=["NORMAL", "PNEUMONIA"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NORMAL","PNEUMONIA"]
)

fig, ax = plt.subplots(figsize=(6,6))

disp.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

plt.figure(figsize=(8,5))

plt.hist(
    df["confidence"],
    bins=20
)

plt.xlabel("Confidence (%)")

plt.ylabel("Images")

plt.title("Prediction Confidence Distribution")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "confidence_histogram.png",
    dpi=300
)

plt.close()

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp)

print("\n" + "=" * 60)

print("External Dataset Evaluation")

print("=" * 60)

print(f"Total Images : {len(df)}")

print(f"Correct      : {df['correct'].sum()}")

print(f"Incorrect    : {len(df) - df['correct'].sum()}")

print()

print(f"Accuracy     : {accuracy:.4f}")

print(f"Precision    : {precision:.4f}")

print(f"Recall       : {recall:.4f}")

print(f"F1 Score     : {f1:.4f}")

print(f"Specificity  : {specificity:.4f}")

print()

print("Actual Class Distribution")

print(df["actual"].value_counts())

print()

print("Predicted Class Distribution")

print(df["prediction"].value_counts())

print("=" * 60)

summary = {

    "total_images": len(df),

    "correct": int(df["correct"].sum()),

    "incorrect": int(
        len(df)-df["correct"].sum()
    ),

    "accuracy": float(accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "specificity": float(specificity)

}

with open(
    OUTPUT_DIR / "summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )

elapsed_time = time.time() - start_time

print(f"\nExecution Time : {elapsed_time:.2f} seconds")