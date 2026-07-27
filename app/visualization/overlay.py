import cv2
import numpy as np


def overlay_heatmap(
    original_image,
    heatmap,
    alpha=0.4
):
    """
    Overlay Grad-CAM heatmap on the original image.

    Parameters
    ----------
    original_image : np.ndarray
        Original RGB image.

    heatmap : np.ndarray
        Grad-CAM heatmap (7x7).

    alpha : float
        Heatmap transparency.
    """

    # Resize heatmap to image size
    heatmap = cv2.resize(
        heatmap,
        (
            original_image.shape[1],
            original_image.shape[0]
        )
    )

    # Convert heatmap to 0-255
    heatmap = np.uint8(255 * heatmap)

    # Apply color map
    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    # OpenCV uses BGR
    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_image,
        1 - alpha,
        heatmap,
        alpha,
        0
    )

    return overlay