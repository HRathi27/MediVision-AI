import time


import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import tempfile


from app.inference.predictor import Predictor


from app.services.report_service import ReportService
from app.inference.chest_detector_predictor import (
    ChestDetectorPredictor
)

@st.cache_resource
def load_chest_detector():
    return ChestDetectorPredictor()
@st.cache_resource(show_spinner=False)
def load_predictor():
    return Predictor()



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
- AI-assisted Recommendation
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

    image_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=Path(uploaded_file.name).suffix
        ) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            image_path = temp_file.name

        st.success("Image uploaded successfully.")

        # STEP 1: Load and run chest detector
        with st.spinner("Checking whether the uploaded image is a chest X-ray..."):
            chest_detector = load_chest_detector()
            is_chest_xray = chest_detector.predict(image_path)

        # STEP 2: Reject non-chest images
        if not is_chest_xray:

            st.error(
                "❌ Invalid Image: This does not appear to be "
                "a chest X-ray. Please upload a valid chest X-ray."
            )

            st.warning(
                "Pneumonia analysis was not performed."
            )

        # STEP 3: Run pneumonia detection only for valid chest X-rays
        else:

            with st.spinner("Analyzing chest X-ray for pneumonia..."):

                predictor = load_predictor()
                report_service = ReportService()

                prediction, confidence = predictor.predict(image_path)

             confidence *= 100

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
                        "Please consult a qualified healthcare "
                        "professional for further evaluation."
                    )
                else:
                    st.success("🟢 NO PNEUMONIA DETECTED")

                    recommendation = (
                        "If symptoms persist, please consult a "
                        "qualified healthcare professional."
                    )

                st.metric(
                    label="Confidence",
                    value=f"{confidence:.2f}%"
                )

                st.divider()
                st.markdown("### Recommendation")
                st.info(recommendation)

                st.divider()

                pdf_buffer, report_id = (
                    report_service.generate_patient_report(prediction)
                )

                st.download_button(
                    label="📄 Download Patient Report",
                    data=pdf_buffer,
                    file_name=f"MediVision_Report_{report_id}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

    except Exception as exc:
        st.error("An error occurred during image analysis.")
        st.exception(exc)

    finally:
        if image_path and Path(image_path).exists():
            Path(image_path).unlink(missing_ok=True)
