"""
=========================================
Test Data Augmentation
=========================================
"""

import matplotlib.pyplot as plt

from app.preprocessing.dataset import load_datasets
from app.preprocessing.augmentation import data_augmentation

train_ds, _, _ = load_datasets()

images, labels = next(iter(train_ds))

plt.figure(figsize=(12, 12))

for i in range(9):

    augmented = data_augmentation(images[i:i+1], training=True)

    plt.subplot(3, 3, i + 1)

    plt.imshow(augmented[0].numpy().astype("uint8"))

    plt.axis("off")

plt.tight_layout()

plt.show()