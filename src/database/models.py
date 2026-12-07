"""Pseudonymous patient, wound, observation, and prediction records."""

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.database import Base


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pseudonymous_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    wounds: Mapped[list["Wound"]] = relationship(back_populates="patient")


class Wound(Base):
    __tablename__ = "wounds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    wound_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    patient: Mapped["Patient"] = relationship(back_populates="wounds")
    observations: Mapped[list["Observation"]] = relationship(back_populates="wound")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[int] = mapped_column(ForeignKey("observations.id"), nullable=False)
    classification_result: Mapped[str] = mapped_column(String(32), nullable=False)
    classification_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    segmentation_available: Mapped[bool] = mapped_column(nullable=False, default=False)
    wound_area_pixels: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)


class Observation(Base):
    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    observation_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    wound_id: Mapped[int] = mapped_column(ForeignKey("wounds.id"), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    original_image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    predicted_mask_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    area_pixels: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    image_quality_status: Mapped[str] = mapped_column(String(32), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    physical_area_cm2: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    wound: Mapped["Wound"] = relationship(back_populates="observations")
