"""Repository operations for pseudonymous wound observations."""

from datetime import datetime

from sqlalchemy.orm import Session

from src.database.models import Observation, Patient, Wound


def create_patient(session: Session, pseudonymous_id: str) -> Patient:
    patient = Patient(pseudonymous_id=pseudonymous_id)
    session.add(patient)
    session.commit()
    session.refresh(patient)
    return patient


def create_wound(session: Session, patient_id: int, wound_id: str) -> Wound:
    wound = Wound(wound_id=wound_id, patient_id=patient_id)
    session.add(wound)
    session.commit()
    session.refresh(wound)
    return wound


def create_observation(
    session: Session,
    wound_db_id: int,
    observation_id: str,
    observed_at: datetime,
    original_image_path: str,
    area_pixels: float,
    confidence: float,
    image_quality_status: str,
    model_version: str,
    predicted_mask_path: str | None = None,
    physical_area_cm2: float | None = None,
    notes: str | None = None,
) -> Observation:
    observation = Observation(
        observation_id=observation_id,
        wound_id=wound_db_id,
        observed_at=observed_at,
        original_image_path=original_image_path,
        predicted_mask_path=predicted_mask_path,
        area_pixels=area_pixels,
        confidence=confidence,
        image_quality_status=image_quality_status,
        model_version=model_version,
        physical_area_cm2=physical_area_cm2,
        notes=notes,
    )
    session.add(observation)
    session.commit()
    session.refresh(observation)
    return observation
