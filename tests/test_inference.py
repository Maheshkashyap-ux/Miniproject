from PIL import Image
import base64
import json
import tempfile
from pathlib import Path

from src.inference.wound_assessment import WoundAssessmentService


def test_inference_reports_unavailable_checkpoints_without_fake_prediction():
    with tempfile.TemporaryDirectory() as directory:
        image_path = f"{directory}/wound.jpg"
        Image.new("RGB", (128, 128), "red").save(image_path)

        service = WoundAssessmentService()
        result = service.assess(image_path)

        assert result["wound_presence_prediction"] is None
        assert result["segmentation_mask"] is None
        assert result["wound_area_pixels"] is None
        assert any("Classification checkpoint unavailable" in warning for warning in result["warnings"])


def test_actual_checkpoints_process_all_three_dataset_image_sources():
    project_root = Path(__file__).resolve().parents[1]
    service = WoundAssessmentService(
        project_root / "models/classification/best_model.pth",
        project_root / "models/segmentation/best_model.pth",
    )

    lower_image = sorted((project_root / "data/raw/lower_limb_v3/wound_main").glob("*.jpg"))[0]
    co2_image = sorted((project_root / "data/raw/co2wounds/JPEGImages").glob("*"))[0]

    surg_payload = None
    for json_path in sorted((project_root / "data/raw/surgwound").glob("*question.json")):
        for record in json.loads(json_path.read_text(encoding="utf-8")):
            if record.get("field") == "Healing Status" and record.get("image"):
                surg_payload = record["image"]
                break
        if surg_payload:
            break

    assert surg_payload
    with tempfile.TemporaryDirectory() as directory:
        surg_image = Path(directory) / "surgwound.jpg"
        surg_image.write_bytes(base64.b64decode(surg_payload))

        for image_path in (lower_image, co2_image, surg_image):
            result = service.assess(image_path)
            assert result["wound_presence_prediction"] in {"Wound", "Healthy"}
            assert result["segmentation_mask"] is not None
            assert result["wound_area_pixels"] is not None
            assert result["model_version"]
