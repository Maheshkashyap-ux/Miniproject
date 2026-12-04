from fastapi.testclient import TestClient

from src.api.main import app


def test_health_and_disclaimer_state():
    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["segmentation_model_trained"] is False


def test_patient_wound_observation_api(tmp_path, monkeypatch):
    monkeypatch.setattr("src.api.main.SessionLocal", None)
