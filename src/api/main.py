"""FastAPI application for WoundTrack Edge monitoring records."""

from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.database.database import SessionLocal, init_db
from src.database.models import Observation, Patient, Wound
from src.database.repository import create_observation, create_patient, create_wound

@asynccontextmanager
async def lifespan(application: FastAPI):
    init_db()
    yield


app = FastAPI(title="WoundTrack Edge", version="0.1.0", lifespan=lifespan)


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
