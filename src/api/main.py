"""FastAPI application for WoundTrack Edge monitoring records."""

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

from src.database.database import SessionLocal, init_db
from src.database.models import Observation, Patient, Wound
from src.database.repository import create_observation, create_patient, create_wound
from src.inference.wound_assessment import WoundAssessmentService

@asynccontextmanager
async def lifespan(application: FastAPI):
    init_db()
    yield


app = FastAPI(title="WoundTrack Edge", version="0.1.0", lifespan=lifespan)
assessment_service = WoundAssessmentService(
    classification_checkpoint="models/classification/best_model.pth",
    segmentation_checkpoint="models/segmentation/best_model.pth",
)


class PatientCreate(BaseModel):
    pseudonymous_id: str = Field(min_length=1, max_length=64)


class WoundCreate(BaseModel):
    patient_id: int
    wound_id: str = Field(min_length=1, max_length=64)


class ObservationCreate(BaseModel):
    wound_db_id: int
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


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "segmentation_model_trained": False, "classification_model_trained": False}


@app.post("/patients")
def add_patient(payload: PatientCreate) -> dict:
    with SessionLocal() as session:
        existing = session.query(Patient).filter_by(pseudonymous_id=payload.pseudonymous_id).first()
        if existing:
            raise HTTPException(status_code=409, detail="Pseudonymous patient ID already exists")
        patient = create_patient(session, payload.pseudonymous_id)
        return {"id": patient.id, "pseudonymous_id": patient.pseudonymous_id}


@app.post("/wounds")
def add_wound(payload: WoundCreate) -> dict:
    with SessionLocal() as session:
        patient = session.get(Patient, payload.patient_id)
        if patient is None:
            raise HTTPException(status_code=404, detail="Patient not found")
        wound = create_wound(session, payload.patient_id, payload.wound_id)
        return {"id": wound.id, "wound_id": wound.wound_id, "patient_id": wound.patient_id}


@app.post("/assess/upload")
async def assess_upload(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image format")

    upload_root = Path("data/processed/uploads")
    upload_root.mkdir(parents=True, exist_ok=True)
    destination = upload_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename or 'upload'}"
    destination.write_bytes(await file.read())

    try:
        result = assessment_service.assess(destination)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    mask = result.pop("segmentation_mask", None)
    if mask is not None:
        result["segmentation_mask_available"] = True
    else:
        result["segmentation_mask_available"] = False
    return result


@app.post("/observations")
def add_observation(payload: ObservationCreate) -> dict:
    with SessionLocal() as session:
        wound = session.get(Wound, payload.wound_db_id)
        if wound is None:
            raise HTTPException(status_code=404, detail="Wound not found")
        observation = create_observation(
            session,
            payload.wound_db_id,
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


@app.get("/wounds/{wound_db_id}/observations")
def wound_observations(wound_db_id: int) -> dict:
    with SessionLocal() as session:
        wound = session.get(Wound, wound_db_id)
        if wound is None:
            raise HTTPException(status_code=404, detail="Wound not found")
        observations = session.query(Observation).filter_by(wound_id=wound_db_id).order_by(Observation.observed_at).all()
        return {
            "wound_id": wound.wound_id,
            "observations": [
                {
                    "observation_id": item.observation_id,
                    "observed_at": item.observed_at.isoformat(),
                    "area_pixels": item.area_pixels,
                    "confidence": item.confidence,
                    "model_version": item.model_version,
                }
                for item in observations
            ],
        }
