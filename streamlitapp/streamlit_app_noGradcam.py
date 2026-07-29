import time
start = time.perf_counter()

import sys
from pathlib import Path
print(f"Imports completed in {time.perf_counter()-start:.2f}s")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import tempfile
print(f"Imports completed in {time.perf_counter()-start:.2f}s")

from app.inference.predictor import Predictor
print(f"Imports completed in {time.perf_counter()-start:.2f}s")

from app.services.report_service import ReportService
print(f"Imports completed in {time.perf_counter()-start:.2f}s")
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

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=Path(uploaded_file.name).suffix
    ) as temp_file:

        temp_file.write(uploaded_file.getbuffer())

        image_path = temp_file.name

    st.success("Image uploaded successfully.")

    progress_container = st.empty()

    with progress_container.container():

        st.markdown("### 🩺 MediVision AI Analysis")

        status = st.empty()

        progress = st.progress(0)

        stages = [
            (10, "🚀 Starting analysis..."),
            (25, "🩺 Loading AI model..."),
            (50, "📷 Processing Chest X-ray..."),
            (75, "🧠 Running AI analysis..."),
            (90, "📄 Generating patient report..."),
        ]

        current = 0

        for target, message in stages:

            status.markdown(f"**{message}**")

            while current < target:
                current += 1
                progress.progress(current)
                time.sleep(0.02)

        predictor = load_predictor()

        report_service = ReportService()

        prediction, confidence = predictor.predict(image_path)

        while current < 100:
            current += 1
            progress.progress(current)
            time.sleep(0.01)

        status.success("✅ Analysis Complete")

        time.sleep(0.5)

    progress_container.empty()
    confidence *= 100
    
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