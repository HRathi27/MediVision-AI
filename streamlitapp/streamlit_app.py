
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import tempfile

from app.inference.predictor import Predictor
import tensorflow as tf
import numpy as np

from app.config import IMAGE_SIZE
from app.inference.preprocess import preprocess_image
from app.visualization.gradcam import GradCAM
from app.services.report_service import ReportService
@st.cache_resource(show_spinner=False)
def load_predictor():
    return Predictor()
@st.cache_resource(show_spinner=False)
def load_gradcam(model):
    return GradCAM(model)


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="MediVision AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("🩺 MediVision AI")

st.sidebar.markdown(
    """
AI-powered pneumonia detection from Chest X-ray images.

### Capabilities

- Pneumonia Detection
- Confidence Score
- Grad-CAM Visualization
- Report Generation

---
Developed for educational purposes.
"""
)


# --------------------------------------------------
# Main Title
# --------------------------------------------------

st.title("🩺 MediVision AI")

st.subheader(
    "AI-powered Chest X-ray Analysis for Pneumonia Detection"
)

st.write(
    "Upload a chest X-ray image to analyze it using the trained AI model."
)


st.divider()


# --------------------------------------------------
# File Upload
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Chest X-ray",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=Path(uploaded_file.name).suffix
    ) as temp_file:

        temp_file.write(uploaded_file.getbuffer())

        image_path = temp_file.name

    st.success("Image uploaded successfully.")

    with st.spinner("Analyzing Chest X-ray..."):
        predictor = load_predictor()
        report_service = ReportService()
        gradcam = load_gradcam(predictor.model)
        prediction, confidence = predictor.predict(
            image_path
        )
    
    confidence *= 100
    # --------------------------------------------------
    # Grad-CAM
    # --------------------------------------------------

    original_image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    original_image = tf.keras.utils.img_to_array(
        original_image
    )

    original_image = original_image.astype(np.uint8)

    processed_image = preprocess_image(
        image_path
    )

    heatmap = gradcam.compute_heatmap(
        processed_image
    )

    overlay = gradcam.overlay(
        original_image,
        heatmap
    )
# --------------------------------------------------
# Result
# --------------------------------------------------


    col1, col2 = st.columns([1, 1])
    with col1:

        st.subheader("Uploaded Chest X-ray")

        st.image(
            image_path,
            use_container_width=True
        )

    with col2:

        st.subheader("Analysis Result")

        st.divider()

        if prediction == "PNEUMONIA":

            st.error("🔴 PNEUMONIA DETECTED")

            recommendation = (
                "Please consult a qualified healthcare professional for further evaluation."
            )

        else:

            st.success("🟢 NO PNEUMONIA DETECTED")

            recommendation = (
                "If symptoms persist, please consult a qualified healthcare professional."
            )

        st.metric(
            label="Confidence",
            value=f"{confidence:.2f}%"
        )

        st.divider()

        st.markdown("### Recommendation")

        st.info(recommendation)

        st.divider()

        pdf_buffer, report_id = report_service.generate_patient_report(
        prediction
        )

        st.download_button(
            label="📄 Download Patient Report",
            data=pdf_buffer,
            file_name=f"MediVision_Report_{report_id}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        
    st.divider()

    st.subheader("Grad-CAM Visualization")

    left, center, right = st.columns([1, 3, 1])

    with center:

        st.image(
            overlay,
            caption="Grad-CAM Heatmap Overlay",
            use_container_width=True
        )