"""MediVision AI - polished local Streamlit interface.

Place this file inside the project's streamlitapp/ directory and run:
    streamlit run streamlitapp/streamlit_app_hybrid.py

The existing chest detector, pneumonia predictor, and report service are reused.
No model architecture, weights, preprocessing, or thresholds are changed here.
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.inference.predictor import Predictor
from app.inference.chest_detector_predictor import ChestDetectorPredictor
from app.services.report_service import ReportService


# -----------------------------------------------------------------------------
# Page configuration and reusable resources
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MediVision AI | Chest X-ray Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_chest_detector():
    return ChestDetectorPredictor()


@st.cache_resource(show_spinner=False)
def load_pneumonia_predictor():
    return Predictor()


# -----------------------------------------------------------------------------
# Styling: hybrid theme (dark sidebar + light workspace)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --mv-navy: #101d33;
        --mv-navy-2: #172943;
        --mv-teal: #119c9a;
        --mv-teal-dark: #087d7c;
        --mv-ink: #18263b;
        --mv-muted: #6d7b8f;
        --mv-line: #e6ebf1;
        --mv-panel: #ffffff;
        --mv-bg: #f4f7fb;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp { background: var(--mv-bg); color: var(--mv-ink); }
    [data-testid="stHeader"] { background: rgba(244,247,251,.92); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--mv-navy) 0%, #14263f 100%);
        border-right: 1px solid rgba(255,255,255,.06);
    }
    [data-testid="stSidebar"] * { color: #eaf1fa; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 9px 12px;
        border-radius: 10px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,.08);
    }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--mv-ink); }
    h1 { letter-spacing: -1.2px; }
    p, li { color: #536277; }
    .mv-brand { display:flex; align-items:center; gap:11px; margin: 4px 0 26px; }
    .mv-logo {
        width:42px; height:42px; border-radius:13px; display:flex; align-items:center;
        justify-content:center; background:linear-gradient(135deg,#21c3b5,#087d91);
        color:white; font-size:21px; box-shadow:0 8px 22px rgba(17,156,154,.25);
    }
    .mv-brand-name { font:800 19px 'Manrope',sans-serif; color:#fff; line-height:1.1; }
    .mv-brand-sub { color:#a9bbd0; font-size:11px; margin-top:4px; letter-spacing:.7px; text-transform:uppercase; }
    .mv-eyebrow { color:var(--mv-teal-dark); text-transform:uppercase; letter-spacing:1.5px;
        font-size:11px; font-weight:700; margin-bottom:8px; }
    .mv-hero {
        background:linear-gradient(115deg,#fff 0%,#f0fbfb 100%);
        border:1px solid #e2eeee; border-radius:20px; padding:30px 32px;
        box-shadow:0 8px 28px rgba(22,45,70,.045); margin-bottom:22px;
    }
    .mv-hero h1 { font-size:34px; margin:0 0 9px; }
    .mv-hero p { max-width:720px; margin:0; font-size:15px; line-height:1.7; }
    .mv-card {
        background:var(--mv-panel); border:1px solid var(--mv-line); border-radius:16px;
        padding:20px 21px; box-shadow:0 5px 18px rgba(22,45,70,.035); height:100%;
    }
    .mv-card-kicker { color:var(--mv-muted); font-size:12px; font-weight:600; margin-bottom:9px; }
    .mv-card-value { color:var(--mv-ink); font:800 25px 'Manrope',sans-serif; }
    .mv-card-note { color:var(--mv-muted); font-size:12px; margin-top:6px; }
    .mv-icon {
        width:39px; height:39px; border-radius:12px; display:flex; align-items:center;
        justify-content:center; background:#e7f7f6; color:#087d7c; font-size:19px; margin-bottom:14px;
    }
    .mv-section-title { font:700 19px 'Manrope',sans-serif; color:var(--mv-ink); margin:10px 0 13px; }
    .mv-muted { color:var(--mv-muted); font-size:13px; }
    .mv-step { display:flex; gap:13px; align-items:flex-start; padding:13px 0; border-bottom:1px solid #edf0f4; }
    .mv-step:last-child { border-bottom:0; }
    .mv-step-num { min-width:29px; height:29px; border-radius:9px; display:flex; align-items:center;
        justify-content:center; background:#e8f7f6; color:#087d7c; font-weight:700; font-size:12px; }
    .mv-step-title { color:var(--mv-ink); font-weight:700; font-size:13px; }
    .mv-step-desc { color:var(--mv-muted); font-size:12px; margin-top:3px; }
    .mv-result-good { background:#eaf7f0; border:1px solid #ccebd9; border-radius:14px; padding:17px; }
    .mv-result-warn { background:#fff1f0; border:1px solid #f4d4d1; border-radius:14px; padding:17px; }
    .mv-result-title { font:800 18px 'Manrope',sans-serif; margin-bottom:5px; }
    .mv-footer { color:#8b98a9; font-size:11px; text-align:center; padding-top:24px; }
    div.stButton > button, div.stDownloadButton > button {
        border-radius:10px; min-height:43px; font-weight:700; border:1px solid #0d9290;
    }
    div.stButton > button[kind="primary"] {
        background:linear-gradient(100deg,#119c9a,#087d91); color:white;
    }
    [data-testid="stFileUploader"] {
        background:#fff; border:1px dashed #a9c9ca; border-radius:14px; padding:10px;
    }
    hr { border-color:var(--mv-line); }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
    
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None


# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="mv-brand">
            <div class="mv-logo">✚</div>
            <div>
                <div class="mv-brand-name">MediVision AI</div>
                <div class="mv-brand-sub">Intelligent X-ray screening</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='color:#8fa4bd;font-size:10px;font-weight:700;letter-spacing:1.4px;margin:8px 0 9px;'>WORKSPACE</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Dashboard", "New Analysis", "About Project"],
        index=["Dashboard", "New Analysis", "About Project"].index(st.session_state.page),
        label_visibility="collapsed",
    )
    st.session_state.page = page
    st.markdown("<div style='height:22px'></div><hr style='border-color:#2c4059'>", unsafe_allow_html=True)
    st.markdown("<div style='color:#a9bbd0;font-size:12px;line-height:1.7'>A local demonstration interface for AI-assisted chest X-ray screening.</div>", unsafe_allow_html=True)
    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#8fa4bd;font-size:10px;font-weight:700;letter-spacing:1.2px'>SYSTEM</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#dce8f5;font-size:12px;margin-top:8px'>● Local application</div>", unsafe_allow_html=True)
    st.markdown("<div style='color:#8fa4bd;font-size:11px;margin-top:4px'>Models loaded when analysis starts</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Dashboard
# -----------------------------------------------------------------------------
if page == "Dashboard":
    st.markdown(
        """
        <div class="mv-hero">
            <div class="mv-eyebrow">MEDICAL IMAGING • AI ASSISTED SCREENING</div>
            <h1>Welcome to MediVision AI</h1>
            <p>A streamlined workspace for validating chest X-ray images and running an AI-based pneumonia classification model. Upload an image to begin an analysis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3)
    with a:
        st.markdown("<div class='mv-card'><div class='mv-icon'>⌕</div><div class='mv-card-kicker'>IMAGE VALIDATION</div><div class='mv-card-value'>Chest X-ray</div><div class='mv-card-note'>Screens uploads before classification</div></div>", unsafe_allow_html=True)
    with b:
        st.markdown("<div class='mv-card'><div class='mv-icon'>✧</div><div class='mv-card-kicker'>CLASSIFICATION</div><div class='mv-card-value'>Pneumonia AI</div><div class='mv-card-note'>EfficientNetB0-based model</div></div>", unsafe_allow_html=True)
    with c:
        st.markdown("<div class='mv-card'><div class='mv-icon'>▤</div><div class='mv-card-kicker'>DOCUMENTATION</div><div class='mv-card-value'>PDF Report</div><div class='mv-card-note'>Downloadable patient summary</div></div>", unsafe_allow_html=True)

    st.markdown("<div class='mv-section-title'>Get started</div>", unsafe_allow_html=True)
    left, right = st.columns([1.25, 1])
    with left:
        with st.container(border=True):
            st.markdown("#### Start a new analysis")
            st.write("Upload a JPG or PNG image. MediVision AI first checks whether the image is a chest X-ray, then runs pneumonia classification only if it passes validation.")
            if st.button("＋  Start new analysis", type="primary", use_container_width=True):
                st.session_state.page = "New Analysis"
                st.rerun()
    with right:
        with st.container(border=True):
            st.markdown("#### Analysis workflow")
            st.markdown("<div class='mv-step'><div class='mv-step-num'>01</div><div><div class='mv-step-title'>Upload image</div><div class='mv-step-desc'>Select a chest X-ray image.</div></div></div><div class='mv-step'><div class='mv-step-num'>02</div><div><div class='mv-step-title'>Validate image</div><div class='mv-step-desc'>Reject images that are not recognized as chest X-rays.</div></div></div><div class='mv-step'><div class='mv-step-num'>03</div><div><div class='mv-step-title'>Analyze and report</div><div class='mv-step-desc'>Run classification and generate a PDF summary.</div></div></div>", unsafe_allow_html=True)

    if st.session_state.analysis_result:
        st.markdown("<div class='mv-section-title'>Latest analysis</div>", unsafe_allow_html=True)
        result = st.session_state.analysis_result
        with st.container(border=True):
            st.write(f"**File:** {result['filename']}")
            st.write(f"**Result:** {result['prediction']}")
            st.caption("This is the most recent result in this application session.")
            if st.button("View latest result", use_container_width=False):
                st.session_state.page = "New Analysis"
                st.rerun()


# -----------------------------------------------------------------------------
# New Analysis
# -----------------------------------------------------------------------------
elif page == "New Analysis":
    st.markdown("<div class='mv-eyebrow'>WORKSPACE / NEW ANALYSIS</div>", unsafe_allow_html=True)
    st.title("New X-ray analysis")
    st.markdown("<p class='mv-muted'>Upload a chest X-ray image for validation and AI-assisted pneumonia screening.</p>", unsafe_allow_html=True)

    upload_col, info_col = st.columns([1.35, 0.85], gap="large")
    with upload_col:
        with st.container(border=True):
            st.markdown("#### Upload image")
            uploaded_file = st.file_uploader(
                "Choose a chest X-ray image",
                type=["jpg", "jpeg", "png"],
                help="Supported formats: JPG, JPEG and PNG.",
                key="xray_uploader",
            )
            if uploaded_file is not None:
                image_bytes = uploaded_file.getvalue()
                st.image(image_bytes, caption=uploaded_file.name, use_container_width=True)
                run_analysis = st.button("Run AI analysis", type="primary", use_container_width=True)
            else:
                run_analysis = False
                st.markdown("<div style='padding:24px 8px;text-align:center;color:#8492a5'><div style='font-size:34px'>＋</div><b>Choose an image to begin</b><br><span style='font-size:12px'>Your image is processed locally by this application.</span></div>", unsafe_allow_html=True)

    with info_col:
        with st.container(border=True):
            st.markdown("#### Before you begin")
            st.markdown("<div class='mv-step'><div class='mv-step-num'>1</div><div><div class='mv-step-title'>Use a chest X-ray</div><div class='mv-step-desc'>The validation model checks the uploaded image first.</div></div></div><div class='mv-step'><div class='mv-step-num'>2</div><div><div class='mv-step-title'>Use a clear image</div><div class='mv-step-desc'>Avoid heavily blurred, cropped or obstructed images.</div></div></div><div class='mv-step'><div class='mv-step-num'>3</div><div><div class='mv-step-title'>Review the result</div><div class='mv-step-desc'>The output is an educational AI screening result, not a clinical diagnosis.</div></div></div>", unsafe_allow_html=True)

    if uploaded_file is not None and run_analysis:
        temp_path = None
        try:
            suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(uploaded_file.getbuffer())
                temp_path = temp_file.name

            with st.status("Starting image validation...", expanded=True) as status:
                st.write("Loading chest X-ray validation model...")
                chest_detector = load_chest_detector()
                st.write("Checking the uploaded image...")
                is_chest_xray = chest_detector.predict(temp_path)

                if not is_chest_xray:
                    status.update(label="Image validation complete", state="error", expanded=False)
                    st.session_state.analysis_result = {
                        "valid": False,
                        "filename": uploaded_file.name,
                        "message": "The uploaded image was not accepted as a chest X-ray.",
                    }
                else:
                    st.write("Image accepted. Loading pneumonia classification model...")
                    predictor = load_pneumonia_predictor()
                    prediction, confidence = predictor.predict(temp_path)
                    confidence = float(confidence) * 100.0

                    st.write("Generating patient report...")
                    pdf_buffer = None
                    report_id = None
                    report_error = None
                    try:
                        report_service = ReportService()
                        pdf_buffer, report_id = report_service.generate_patient_report(prediction)
                        if hasattr(pdf_buffer, "getvalue"):
                            pdf_bytes = pdf_buffer.getvalue()
                        else:
                            pdf_bytes = bytes(pdf_buffer)
                    except Exception as report_exc:
                        pdf_bytes = None
                        report_error = str(report_exc)

                    st.session_state.analysis_result = {
                        "valid": True,
                        "filename": uploaded_file.name,
                        "image_bytes": uploaded_file.getvalue(),
                        "prediction": prediction,
                        "confidence": confidence,
                        "pdf_bytes": pdf_bytes,
                        "report_id": report_id,
                        "report_error": report_error,
                    }
                    status.update(label="Analysis completed", state="complete", expanded=False)

        except Exception as exc:
            st.error("The analysis could not be completed. Check the terminal for details.")
            st.exception(exc)
        finally:
            if temp_path and Path(temp_path).exists():
                Path(temp_path).unlink(missing_ok=True)

    # Render result outside the status/progress container so rejection messages remain visible.
    result = st.session_state.analysis_result
    if result and result.get("filename") == (uploaded_file.name if uploaded_file else result.get("filename")):
        st.markdown("<div class='mv-section-title'>Analysis outcome</div>", unsafe_allow_html=True)
        if not result.get("valid"):
            st.error("Invalid image: this upload was not accepted as a chest X-ray.")
            st.info("Pneumonia analysis was not performed. Please upload a valid chest X-ray.")
        else:
            result_col, image_col = st.columns([1.1, 0.9], gap="large")
            with result_col:
                if result["prediction"] == "PNEUMONIA":
                    st.markdown(f"<div class='mv-result-warn'><div class='mv-result-title' style='color:#a93632'>● Pneumonia detected</div><div style='color:#76504e;font-size:13px'>The model classified this image as PNEUMONIA.</div></div>", unsafe_allow_html=True)
                    recommendation = "Please consult a qualified healthcare professional for further evaluation."
                else:
                    st.markdown("<div class='mv-result-good'><div class='mv-result-title' style='color:#18734b'>● No pneumonia detected</div><div style='color:#4c7561;font-size:13px'>The model classified this image as NORMAL.</div></div>", unsafe_allow_html=True)
                    recommendation = "If symptoms persist, please consult a qualified healthcare professional."

                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                with m1:
                    st.metric("Model confidence", f"{result['confidence']:.2f}%")
                with m2:
                    st.metric("Report ID", result["report_id"] or "Not generated")
                with st.container(border=True):
                    st.markdown("**Recommendation**")
                    st.write(recommendation)
                if result.get("pdf_bytes"):
                    st.download_button(
                        "Download patient report (PDF)",
                        data=result["pdf_bytes"],
                        file_name=f"MediVision_Report_{result['report_id'] or 'report'}.pdf",
                        mime="application/pdf",
                        type="primary",
                        use_container_width=True,
                    )
                elif result.get("report_error"):
                    st.warning(f"Prediction completed, but the PDF report could not be generated: {result['report_error']}")
            with image_col:
                with st.container(border=True):
                    st.markdown("**Uploaded image**")
                    st.image(result["image_bytes"], use_container_width=True)
            st.caption("Educational demonstration only. This AI output is not a substitute for professional medical assessment.")


# -----------------------------------------------------------------------------
# About
# -----------------------------------------------------------------------------
elif page == "About Project":
    st.markdown("<div class='mv-eyebrow'>ABOUT THE PROJECT</div>", unsafe_allow_html=True)
    st.title("MediVision AI")
    st.markdown("A medical-imaging project demonstrating a two-stage computer-vision workflow for chest X-ray validation and pneumonia classification.")

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Project workflow")
            st.markdown("**Stage 1 — Chest image validation**  \nA binary image classifier checks whether an uploaded image is accepted as a chest X-ray.")
            st.markdown("**Stage 2 — Pneumonia classification**  \nThe existing EfficientNetB0-based classifier predicts NORMAL or PNEUMONIA for images accepted by the first stage.")
            st.markdown("**Stage 3 — Report generation**  \nA PDF summary is generated for the classification result when the report service is available.")
    with right:
        with st.container(border=True):
            st.markdown("#### Technologies")
            st.markdown("- Python\n- Streamlit\n- TensorFlow / Keras\n- EfficientNetB0\n- Scikit-learn\n- ReportLab (PDF reporting, if configured in the project)")
            st.markdown("#### Important note")
            st.write("MediVision AI is an educational demonstration project. It is not validated for clinical use and must not be used to make medical decisions.")


st.markdown("<div class='mv-footer'>MediVision AI · Local demonstration interface · Educational use only</div>", unsafe_allow_html=True)
