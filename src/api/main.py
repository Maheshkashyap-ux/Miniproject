"""FastAPI application for WoundTrack Edge monitoring records."""

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
import json
import numpy as np

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.database.database import SessionLocal, init_db
from src.database.models import Observation, Patient, Wound
from src.database.repository import create_observation, create_patient, create_wound
from src.inference.wound_assessment import WoundAssessmentService

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@asynccontextmanager
async def lifespan(application: FastAPI):
    init_db()
    yield


app = FastAPI(title="WoundTrack Edge", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

assessment_service = WoundAssessmentService(
    classification_checkpoint=PROJECT_ROOT / "models/classification/best_model.pth",
    segmentation_checkpoint=PROJECT_ROOT / "models/segmentation/best_model.pth",
)


class PatientCreate(BaseModel):
    pseudonymous_id: str = Field(min_length=1, max_length=64)


class WoundCreate(BaseModel):
    patient_id: int
    wound_id: str = Field(min_length=1, max_length=64)


class ObservationCreate(BaseModel):
    observation_id: str = Field(min_length=1, max_length=64)
    observed_at: datetime
    original_image_path: str = Field(min_length=1, max_length=512)
    area_pixels: float = Field(gt=0)
    confidence: float = Field(ge=0, le=1)
    image_quality_status: str
    model_version: str
    predicted_mask_path: str | None = None
    physical_area_cm2: float | None = Field(default=None, ge=0)
    notes: str | None = None


def get_wound_by_identifier(session, identifier: str) -> Wound:
    wound = session.query(Wound).filter_by(wound_id=identifier).first()
    if wound is None:
        wound = session.get(Wound, int(identifier)) if identifier.isdigit() else None
    if wound is None:
        raise HTTPException(status_code=404, detail="Wound not found")
    return wound


@app.get("/api/health")
@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "segmentation_model_trained": assessment_service.segmenter_loaded,
        "classification_model_trained": assessment_service.classifier_loaded,
        "device": str(assessment_service.device),
    }


@app.post("/api/patients")
@app.post("/patients")
def add_patient(payload: PatientCreate) -> dict:
    with SessionLocal() as session:
        existing = session.query(Patient).filter_by(pseudonymous_id=payload.pseudonymous_id).first()
        if existing:
            raise HTTPException(status_code=409, detail="Pseudonymous patient ID already exists")
        patient = create_patient(session, payload.pseudonymous_id)
        return {"id": patient.id, "pseudonymous_id": patient.pseudonymous_id}


@app.get("/api/patients")
@app.get("/patients")
def list_patients() -> list[dict]:
    with SessionLocal() as session:
        patients = session.query(Patient).order_by(Patient.created_at.desc()).all()
        return [{"id": patient.id, "pseudonymous_id": patient.pseudonymous_id, "wound_count": len(patient.wounds)} for patient in patients]


@app.get("/api/patients/{patient_id}")
def get_patient(patient_id: str) -> dict:
    with SessionLocal() as session:
        patient = session.query(Patient).filter_by(pseudonymous_id=patient_id).first()
        if patient is None:
            patient = session.get(Patient, int(patient_id)) if patient_id.isdigit() else None
        if patient is None:
            raise HTTPException(status_code=404, detail="Patient not found")
        return {
            "id": patient.id,
            "pseudonymous_id": patient.pseudonymous_id,
            "wounds": [{"id": wound.id, "wound_id": wound.wound_id, "observation_count": len(wound.observations)} for wound in patient.wounds],
        }


@app.post("/api/wounds")
@app.post("/wounds")
def add_wound(payload: WoundCreate) -> dict:
    with SessionLocal() as session:
        patient = session.get(Patient, payload.patient_id)
        if patient is None:
            raise HTTPException(status_code=404, detail="Patient not found")
        existing = session.query(Wound).filter_by(wound_id=payload.wound_id).first()
        if existing:
            raise HTTPException(status_code=409, detail="Wound ID already exists")
        wound = create_wound(session, payload.patient_id, payload.wound_id)
        return {"id": wound.id, "wound_id": wound.wound_id, "patient_id": wound.patient_id}


@app.get("/api/wounds/{wound_id}")
def get_wound(wound_id: str) -> dict:
    with SessionLocal() as session:
        wound = get_wound_by_identifier(session, wound_id)
        return {"id": wound.id, "wound_id": wound.wound_id, "patient_id": wound.patient_id, "observation_count": len(wound.observations)}


@app.post("/api/analyze")
@app.post("/api/assess/upload")
@app.post("/assess/upload")
async def analyze(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image format")

    upload_root = PROJECT_ROOT / "data/processed/uploads"
    upload_root.mkdir(parents=True, exist_ok=True)
    destination = upload_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename or 'upload'}"
    destination.write_bytes(await file.read())

    try:
        result = assessment_service.assess(destination)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    mask = result.pop("segmentation_mask", None)
    result["segmentation_mask_available"] = mask is not None
    if mask is not None:
        from PIL import Image
        mask_path = destination.with_name(destination.stem + "_mask.png")
        mask_image = Image.fromarray(mask)
        mask_image.save(mask_path)
        with Image.open(destination).convert("RGB") as original:
            mask_resized = mask_image.resize(original.size, Image.Resampling.NEAREST)
            overlay = Image.blend(original, Image.new("RGB", original.size, (220, 80, 80)), 0.0)
            overlay = np.asarray(original, dtype=np.uint8).copy()
            mask_np = np.asarray(mask_resized, dtype=np.uint8) > 0
            overlay[mask_np] = (0.55 * overlay[mask_np] + 0.45 * np.array([220, 80, 80])).astype(np.uint8)
            overlay_path = destination.with_name(destination.stem + "_overlay.png")
            Image.fromarray(overlay).save(overlay_path)
        result["segmentation_mask_location"] = str(mask_path)
        result["segmentation_overlay_location"] = str(overlay_path)
    return result


@app.post("/api/wounds/{wound_id}/observations")
def add_observation(wound_id: str, payload: ObservationCreate) -> dict:
    with SessionLocal() as session:
        wound = get_wound_by_identifier(session, wound_id)
        observation = create_observation(
            session,
            wound.id,
            payload.observation_id,
            payload.observed_at,
            payload.original_image_path,
            payload.area_pixels,
            payload.confidence,
            payload.image_quality_status,
            payload.model_version,
            payload.predicted_mask_path,
            payload.physical_area_cm2,
            payload.notes,
        )
        return {"observation_id": observation.observation_id, "area_pixels": observation.area_pixels}


@app.get("/api/wounds/{wound_id}/observations")
@app.get("/api/wounds/{wound_id}/history")
@app.get("/wounds/{wound_db_id}/observations")
def wound_history(wound_id: str = None, wound_db_id: str = None) -> dict:
    identifier = wound_id or wound_db_id
    with SessionLocal() as session:
        wound = get_wound_by_identifier(session, str(identifier))
        observations = session.query(Observation).filter_by(wound_id=wound.id).order_by(Observation.observed_at).all()
        history = [{"observation_id": item.observation_id, "observed_at": item.observed_at.isoformat(), "area_pixels": item.area_pixels, "confidence": item.confidence, "model_version": item.model_version} for item in observations]
        baseline = history[0]["area_pixels"] if history else None
        latest = history[-1]["area_pixels"] if history else None
        reduction = ((baseline - latest) / baseline * 100) if baseline and latest is not None else None
        return {"wound_id": wound.wound_id, "baseline_area_pixels": baseline, "latest_area_pixels": latest, "area_reduction_percent": reduction, "observations": history}


@app.get("/api/model/metrics")
def model_metrics() -> dict:
    metrics_path = PROJECT_ROOT / "reports/model_evaluation/classification_test_metrics.json"
    if not metrics_path.exists():
        return {"classification": {"status": "Independent evaluation pending"}, "segmentation": {"status": "Segmentation evaluation pending"}}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    segmentation_path = PROJECT_ROOT / "reports/segmentation_metrics.json"
    segmentation = json.loads(segmentation_path.read_text(encoding="utf-8")) if segmentation_path.exists() else {"status": "Segmentation evaluation pending"}
    return {"classification": metrics, "segmentation": segmentation, "clinical_validation_status": "Independent clinical validation not performed"}


@app.get("/api/dashboard/summary")
def dashboard_summary() -> dict:
    with SessionLocal() as session:
        patients = session.query(Patient).count()
        wounds = session.query(Wound).count()
        observations = session.query(Observation).count()
        recent = session.query(Observation).order_by(Observation.observed_at.desc()).limit(5).all()
    return {
        "total_registered_patients": patients,
        "monitored_wounds": wounds,
        "recent_observations": observations,
        "pending_reviews": 0,
        "recent_observation_dates": [item.observed_at.isoformat() for item in recent],
        "classification_model_loaded": assessment_service.classifier_loaded,
        "segmentation_model_loaded": assessment_service.segmenter_loaded,
        "clinical_validation_status": "Not performed",
    }
