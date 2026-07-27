import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from app.config import IMAGE_SIZE
from app.inference.preprocess import preprocess_image
from app.visualization.gradcam import GradCAM



class Visualizer:

    def __init__(self, model):

        self.model = model

        self.gradcam = GradCAM(model)

        os.makedirs("results", exist_ok=True)

    def visualize(self, image_path):

        # -----------------------------------
        # Original Image
        # -----------------------------------

        image = tf.keras.utils.load_img(
            image_path,
            target_size=IMAGE_SIZE
        )

        image = tf.keras.utils.img_to_array(image)

        image = image.astype(np.uint8)

        # -----------------------------------
        # Preprocessed Image
        # -----------------------------------

        processed = preprocess_image(image_path)
        prediction = self.model.predict(
            processed,
            verbose=0
        )[0][0]

        label = "PNEUMONIA" if prediction >= 0.5 else "NORMAL"

        confidence = (
            prediction
            if prediction >= 0.5
            else 1-prediction
            ) * 100

        # -----------------------------------
        # Heatmap
        # -----------------------------------

        heatmap = self.gradcam.compute_heatmap(
            processed
        )

        # -----------------------------------
        # Overlay
        # -----------------------------------

        overlay = self.gradcam.overlay(
            image,
            heatmap
        )

        # -----------------------------------
        # Save Images
        # -----------------------------------

        plt.imsave(
            "results/original_image.png",
            image
        )

        plt.imsave(
            "results/gradcam_heatmap.png",
            heatmap,
            cmap="jet"
        )

        plt.imsave(
            "results/gradcam_overlay.png",
            overlay
        )

        # -----------------------------------
        # Display
        # -----------------------------------

        fig = plt.figure(figsize=(15,5))

        plt.subplot(1,3,1)
        plt.imshow(image)
        plt.title("Original")
        plt.axis("off")

        plt.subplot(1,3,2)
        plt.imshow(
            heatmap,
            cmap="jet"
        )
        plt.title("Grad-CAM")
        plt.axis("off")

        plt.subplot(1,3,3)
        plt.imshow(overlay)
        plt.title("Overlay")
        plt.axis("off")

        plt.tight_layout()
        plt.savefig(
            "results/gradcam_visualization.png",
            dpi=300,
            bbox_inches="tight"
)
        plt.show()