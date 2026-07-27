import cv2
import numpy as np
import tensorflow as tf


class GradCAM:

    def __init__(self, model):

        self.model = model

        # EfficientNet backbone
        self.backbone = None

        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                self.backbone = layer
                print(self.backbone.output_shape)
                break

        if self.backbone is None:
            raise ValueError("EfficientNet backbone not found.")

        # Classification head
        self.classifier = tf.keras.Sequential(
            model.layers[2:]
        )

    def compute_heatmap(self, image):

        with tf.GradientTape() as tape:

            conv_output = self.backbone(image, training=False)

            tape.watch(conv_output)

            prediction = self.classifier(
                conv_output,
                training=False
            )
            score=tf.squeeze(prediction)
        
            loss = score

        grads = tape.gradient(loss, conv_output)

        pooled_grads = tf.reduce_mean(
            grads,
            axis=(0, 1, 2)
        )

        conv_output = conv_output[0]

        heatmap = tf.reduce_sum(
            conv_output * pooled_grads,
            axis=-1
        )

        heatmap = tf.maximum(heatmap, 0)

        heatmap = heatmap / (
            tf.reduce_max(heatmap) + 1e-8
        )

        heatmap= heatmap.numpy()
        threshold = 0.30 * np.max(heatmap)
        heatmap[heatmap < threshold] = 0
        
        return heatmap

    def overlay(self, image, heatmap, alpha=0.35):

    # Resize normalized heatmap
        heatmap = cv2.resize(
            heatmap,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )

    # Smooth
        heatmap = cv2.GaussianBlur(
            heatmap,
            (21, 21),
            0
        )

    # Create mask BEFORE applying colors
        mask = heatmap > 0.15

    # Convert to colored heatmap
        colored = np.uint8(255 * heatmap)

        colored = cv2.applyColorMap(
            colored,
            cv2.COLORMAP_JET
        )

        colored = cv2.cvtColor(
            colored,
            cv2.COLOR_BGR2RGB
        )

    # Blend entire image lightly
        overlay = cv2.addWeighted(
            image,
            1 - alpha,
            colored,
            alpha,
            0
        )

    # Restore original pixels where activation is weak
        overlay[~mask] = image[~mask]

        return overlay