from PIL import Image
import tempfile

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
