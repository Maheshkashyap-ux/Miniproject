from fastapi.testclient import TestClient

from src.api.main import app


def test_health_and_disclaimer_state():
    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["segmentation_model_trained"] is False


def test_assessment_upload_rejects_unsupported_format():
    client = TestClient(app)
    response = client.post("/assess/upload", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert response.status_code == 400


def test_api_route_namespace_health_metrics_summary():
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/model/metrics").status_code == 200
    assert client.get("/api/dashboard/summary").status_code == 200


def test_patient_crud_route_smoke():
    client = TestClient(app)
    patient_id = f"P-STAGE4-{__import__('uuid').uuid4().hex[:8]}"

    created = client.post("/api/patients", json={"pseudonymous_id": patient_id})
    assert created.status_code == 200

    listed = client.get("/api/patients")
    assert listed.status_code == 200
    assert any(patient["pseudonymous_id"] == patient_id for patient in listed.json())


def test_patient_wound_observation_api(tmp_path, monkeypatch):
    monkeypatch.setattr("src.api.main.SessionLocal", None)
