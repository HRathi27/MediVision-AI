from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image

# Dataset path
DATASET_PATH = Path("Dataset/chest_xray/train")

classes = ["NORMAL", "PNEUMONIA"]

plt.figure(figsize=(12, 6))

for i, class_name in enumerate(classes):
    class_path = DATASET_PATH / class_name

    # Get all jpeg images
    images = list(class_path.glob("*.jpeg"))

    # Select one random image
    image_path = random.choice(images)

    # Open image
    image = Image.open(image_path)

    # Display image
    plt.subplot(1, 2, i + 1)
    plt.imshow(image, cmap="gray")
    plt.title(class_name)
    plt.axis("off")

plt.suptitle("Sample Chest X-Ray Images")
plt.show()
