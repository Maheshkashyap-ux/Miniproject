from datetime import datetime

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.database.database import Base
from src.database.models import Observation, Patient, Wound
from src.database.repository import create_observation, create_patient, create_wound


def test_patient_wound_observation_relationship(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", future=True)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)()

    patient = create_patient(session, "P-TEST")
    wound = create_wound(session, patient.id, "W-TEST")
    observation = create_observation(
        session,
        wound.id,
        "O-TEST",
        datetime(2026, 12, 4),
        "images/test.jpg",
        1000.0,
        0.91,
        "good",
        "test-model-v1",
    )

    assert observation.wound_id == wound.id
    assert wound.patient_id == patient.id
    assert patient.pseudonymous_id == "P-TEST"
