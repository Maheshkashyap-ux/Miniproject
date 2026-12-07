"""WoundTrack Edge clinical monitoring dashboard."""

from datetime import datetime
from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.database.database import SessionLocal, init_db
from src.database.models import Observation, Patient, Wound
from src.database.repository import create_observation, create_patient, create_wound
from src.inference.wound_assessment import WoundAssessmentService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DISCLAIMER = (
    "WoundTrack Edge provides AI-assisted image analysis and wound-area measurements for monitoring support. "
    "It is not a substitute for professional medical assessment. Clinical decisions must be made by qualified healthcare professionals."
)

st.set_page_config(page_title="WoundTrack Edge", page_icon="W", layout="wide")
init_db()

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #f6f8fb; }
[data-testid="stSidebar"] { background: #163b73; }
[data-testid="stSidebar"] * { color: white; }
[data-testid="stMetric"] { background: white; border: 1px solid #e7edf4; border-radius: 10px; padding: 16px; box-shadow: 0 4px 14px rgba(30,60,100,.06); }
.block-container { padding-top: 1.5rem; }
h1, h2, h3 { color: #17365d; }
</style>
""", unsafe_allow_html=True)

assessment_service = WoundAssessmentService(
    classification_checkpoint=PROJECT_ROOT / "models/classification/best_model.pth",
    segmentation_checkpoint=PROJECT_ROOT / "models/segmentation/best_model.pth",
)

with st.sidebar:
    st.markdown("## WoundTrack Edge")
    page = st.radio("Navigation", ["Dashboard", "Patients", "New assessment", "Follow-up", "Analytics", "Reports", "Settings"])


def database_summary():
    with SessionLocal() as session:
        patients = session.query(Patient).all()
        wounds = session.query(Wound).all()
        observations = session.query(Observation).all()
    return patients, wounds, observations


def wound_options():
    with SessionLocal() as session:
        wounds = session.query(Wound).order_by(Wound.created_at.desc()).all()
        return [(wound.wound_id, wound.id) for wound in wounds]


def save_uploaded(uploaded) -> Path:
    upload_dir = PROJECT_ROOT / "data/processed/uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uploaded.name}"
    destination.write_bytes(uploaded.getbuffer())
    return destination


if page == "Dashboard":
    st.title("Clinical Dashboard")
    patients, wounds, observations = database_summary()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered patients", len(patients))
    c2.metric("Monitored wounds", len(wounds))
    c3.metric("Recent observations", len(observations))
    c4.metric("Pending reviews", 0)

    left, right = st.columns((2, 1))
    with left:
        st.subheader("Healing trajectory overview")
        if observations:
            rows = []
            for observation in sorted(observations, key=lambda item: item.observed_at):
                wound = next((item for item in wounds if item.id == observation.wound_id), None)
                rows.append({"Date": observation.observed_at, "Area pixels": observation.area_pixels, "Wound": wound.wound_id if wound else str(observation.wound_id)})
            frame = pd.DataFrame(rows)
            fig = go.Figure()
            for wound_id, group in frame.groupby("Wound"):
                fig.add_trace(go.Scatter(x=group["Date"], y=group["Area pixels"], mode="lines+markers", name=wound_id))
            fig.update_layout(height=340, margin=dict(l=20, r=20, t=20, b=20), xaxis_title="Observation date", yaxis_title="Wound area (pixels)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No observations have been registered yet.")
    with right:
        st.subheader("System status")
        st.success("API/database operational")
        st.metric("Classification checkpoint", "Loaded" if assessment_service.classifier_loaded else "Unavailable")
        st.metric("Segmentation checkpoint", "Loaded" if assessment_service.segmenter_loaded else "Unavailable")

elif page == "Patients":
    st.title("Patients and wounds")
    patients, wounds, observations = database_summary()

    col1, col2 = st.columns(2)
    with col1:
        pseudonymous_id = st.text_input("Pseudonymous patient ID", key="patient_id")
        if st.button("Register patient"):
            if not pseudonymous_id.strip():
                st.error("Enter a pseudonymous patient ID.")
            else:
                with SessionLocal() as session:
                    if session.query(Patient).filter_by(pseudonymous_id=pseudonymous_id.strip()).first():
                        st.error("That pseudonymous patient ID already exists.")
                    else:
                        patient = create_patient(session, pseudonymous_id.strip())
                        st.success(f"Registered patient record {patient.id}")
    with col2:
        with SessionLocal() as session:
            patient_choices = [(patient.pseudonymous_id, patient.id) for patient in session.query(Patient).all()]
        if patient_choices:
            selected_patient = st.selectbox("Patient", patient_choices, format_func=lambda item: item[0])
            wound_id = st.text_input("Wound ID", key="new_wound_id")
            if st.button("Register wound"):
                if not wound_id.strip():
                    st.error("Enter a wound ID.")
                else:
                    with SessionLocal() as session:
                        if session.query(Wound).filter_by(wound_id=wound_id.strip()).first():
                            st.error("That wound ID already exists.")
                        else:
                            wound = create_wound(session, selected_patient[1], wound_id.strip())
                            st.success(f"Registered wound {wound.wound_id}")

    if wounds:
        rows = []
        for wound in wounds:
            patient = next((item for item in patients if item.id == wound.patient_id), None)
            rows.append({"Wound ID": wound.wound_id, "Patient": patient.pseudonymous_id if patient else "Unknown", "Observations": len(wound.observations), "Created": wound.created_at})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

elif page in {"New assessment", "Follow-up"}:
    st.title("New wound assessment" if page == "New assessment" else "Follow-up assessment")

    source = st.radio("Capture source", ["Upload", "Webcam"], horizontal=True)
    uploaded = st.camera_input("Capture wound photograph") if source == "Webcam" else st.file_uploader("Upload wound photograph", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])

    options = wound_options()
    selected_wound = None
    if page == "Follow-up" and options:
        selected_wound = st.selectbox("Existing wound", options, format_func=lambda item: item[0])
    elif page == "New assessment":
        with SessionLocal() as session:
            patient_choices = [(patient.pseudonymous_id, patient.id) for patient in session.query(Patient).all()]
        if patient_choices:
            patient_choice = st.selectbox("Patient", patient_choices, format_func=lambda item: item[0])
        else:
            st.warning("Register a patient in the Patients screen first.")
            patient_choice = None
        new_wound_id = st.text_input("Wound ID", key="assessment_wound")

    if uploaded:
        st.image(uploaded, caption="Original wound photograph", use_container_width=True)
        if st.button("Run analysis"):
            image_path = save_uploaded(uploaded)
            result = assessment_service.assess(image_path)

            c1, c2, c3 = st.columns(3)
            c1.metric("Wound presence", result["wound_presence_prediction"] or "Pending")
            c2.metric("Classification confidence", f"{result['classification_confidence']:.1%}" if result["classification_confidence"] is not None else "Pending")
            c3.metric("Wound area (pixels)", result["wound_area_pixels"] if result["wound_area_pixels"] is not None else "Pending")

            if result["segmentation_mask"] is not None:
                st.image(result["segmentation_mask"], caption="Segmentation mask", use_container_width=True)
            else:
                st.info("Segmentation checkpoint unavailable.")

            for warning in result["warnings"]:
                st.warning(warning)

            st.session_state["last_assessment"] = {"path": str(image_path), "result": result}

            if st.button("Save observation"):
                if page == "Follow-up" and selected_wound:
                    wound_db_id = selected_wound[1]
                elif page == "New assessment" and patient_choice and new_wound_id.strip():
                    with SessionLocal() as session:
                        existing = session.query(Wound).filter_by(wound_id=new_wound_id.strip()).first()
                        if existing:
                            wound_db_id = existing.id
                        else:
                            wound = create_wound(session, patient_choice[1], new_wound_id.strip())
                            wound_db_id = wound.id
                else:
                    wound_db_id = None

                if wound_db_id:
                    observation_id = f"OBS-{datetime.now().strftime('%Y%m%d%H%M%S')}"
                    area = result["wound_area_pixels"]
                    if area is None:
                        st.error("No segmentation area is available, so the observation was not saved.")
                    else:
                        with SessionLocal() as session:
                            create_observation(session, wound_db_id, observation_id, datetime.now(), str(image_path), float(area), result["classification_confidence"] or 0.0, result["image_quality_status"], result["model_version"])
                        st.success(f"Saved observation {observation_id}")

elif page == "Analytics":
    st.title("AI Analytics")
    metrics_path = PROJECT_ROOT / "reports/model_evaluation/classification_test_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Independent test accuracy", f"{metrics['accuracy']:.2%}")
        c2.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        c3.metric("Healthy F1", f"{metrics['f1_per_class'][0]:.2%}")
        c4.metric("Wound F1", f"{metrics['f1_per_class'][1]:.2%}")
        matrix = metrics["confusion_matrix"]
        fig = go.Figure(go.Heatmap(z=matrix, x=["Healthy", "Wound"], y=["Healthy", "Wound"], colorscale="Blues", text=matrix, texttemplate="%{text}"))
        fig.update_layout(height=360, xaxis_title="Predicted", yaxis_title="Actual")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Independent evaluation pending.")

    st.caption("Segmentation test Dice: 0.409050; IoU: 0.285448. These are dataset-specific, not clinical validation.")

elif page == "Reports":
    st.title("Reports and alerts")
    _, wounds, observations = database_summary()
    for observation in sorted(observations, key=lambda item: item.observed_at, reverse=True)[:10]:
        wound = next((item for item in wounds if item.id == observation.wound_id), None)
        st.write(f"Observation {observation.observation_id} | {observation.observed_at.strftime('%Y-%m-%d %H:%M')} | {observation.area_pixels:.0f} pixels")

    report_text = "WoundTrack Edge Observation Report\n\n" + DISCLAIMER
    st.download_button("Download text report", report_text, file_name="woundtrack_report.txt", mime="text/plain")

    pdf_output = PROJECT_ROOT / "reports" / "woundtrack_report.pdf"
    if st.button("Generate PDF report"):
        from scripts.generate_wound_report import generate_pdf
        generate_pdf(pdf_output, "Overview", [{"observed_at": item.observed_at.isoformat(), "area_pixels": item.area_pixels} for item in observations])
        st.success("PDF report generated")
    if pdf_output.exists():
        st.download_button("Download PDF report", pdf_output.read_bytes(), file_name="woundtrack_report.pdf", mime="application/pdf")

else:
    st.title("Model and system information")
    st.write("Classification: ResNet-18, independent test accuracy 98.10%, ROC-AUC 0.9967.")
    st.write("Segmentation: U-Net one-epoch checkpoint available; test Dice 0.409050, IoU 0.285448.")
    st.write("SurgWound: no segmentation task or longitudinal labels were assumed.")
    st.error(DISCLAIMER)

st.markdown(f"<hr><small>{DISCLAIMER}</small>", unsafe_allow_html=True)
