
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score
)

from app.preprocessing.chest_detector_dataset import (
    load_chest_detector_datasets
)

MODEL_PATH = "saved_models/chest_detector.keras"

# Load validation dataset and model
_, val_ds, _ = load_chest_detector_datasets()

model = tf.keras.models.load_model(MODEL_PATH)

# Collect labels and predictions together in ONE iteration
y_true = []
scores = []

for images, labels in val_ds:

    batch_predictions = model(
        images,
        training=False
    ).numpy().ravel()

    y_true.extend(labels.numpy().ravel().astype(int))
    scores.extend(batch_predictions)

y_true = np.array(y_true)
scores = np.array(scores)

# Check dataset distribution
print("\n========== VALIDATION DATA ==========")
print("CHEST images:", np.sum(y_true == 0))
print("NON_CHEST images:", np.sum(y_true == 1))

# Inspect prediction distributions
for label, name in [(0, "CHEST"), (1, "NON_CHEST")]:

    class_scores = scores[y_true == label]

    print(f"\n{name} prediction scores:")
    print("Minimum:", np.min(class_scores))
    print("Maximum:", np.max(class_scores))
    print("Mean:", np.mean(class_scores))
    print("Median:", np.median(class_scores))
    print("5th percentile:", np.percentile(class_scores, 5))
    print("95th percentile:", np.percentile(class_scores, 95))

# Check performance at current threshold
current_predictions = (scores >= 0.5).astype(int)

print("\n========== CURRENT THRESHOLD ==========")
print("Accuracy:", accuracy_score(y_true, current_predictions))
print("Confusion Matrix:")
print(confusion_matrix(y_true, current_predictions, labels=[0, 1]))

# ROC analysis
auc = roc_auc_score(y_true, scores)

fpr, tpr, thresholds = roc_curve(y_true, scores)

# Youden's J statistic
youden_j = tpr - fpr

best_index = np.argmax(youden_j)

best_threshold = thresholds[best_index]

best_predictions = (scores >= best_threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    best_predictions,
    labels=[0, 1]
).ravel()

chest_recall = tn / (tn + fp)
non_chest_recall = tp / (tp + fn)

print("\n========== ROC ANALYSIS ==========")
print("Validation ROC-AUC:", auc)
print("Best threshold:", best_threshold)
print("CHEST recall:", chest_recall)
print("NON_CHEST recall:", non_chest_recall)
print("Confusion Matrix:")
print(confusion_matrix(y_true, best_predictions, labels=[0, 1]))

# Check whether both recall targets are achievable
valid_indices = np.where(
    (1 - fpr >= 0.99) & (tpr >= 0.99)
)[0]

if len(valid_indices) > 0:
    print("\nA threshold meeting both 99% recall targets exists.")
else:
    print("\nNo threshold meets both 99% recall targets.")
