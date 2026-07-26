"""
=========================================
Data Augmentation
=========================================

This module creates realistic variations of
training images to improve model performance.

Author: Harsh Rathi
"""

import tensorflow as tf

data_augmentation = tf.keras.Sequential(
    [

        # Random rotation
        tf.keras.layers.RandomRotation(
            factor=0.05
        ),

        # Random zoom
        tf.keras.layers.RandomZoom(
            height_factor=0.10,
            width_factor=0.10
        ),

        # Random contrast
        tf.keras.layers.RandomContrast(
            factor=0.10
        ),

    ],
    name="Data_Augmentation"
)