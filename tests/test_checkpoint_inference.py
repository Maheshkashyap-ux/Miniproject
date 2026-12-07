from pathlib import Path

from src.inference.wound_assessment import WoundAssessmentService


def test_combined_checkpoint_inference_loads_both_models():
    classifier = Path("models/classification/best_model.pth")
    segmenter = Path("models/segmentation/best_model.pth")
    assert classifier.exists()
    assert segmenter.exists()

    service = WoundAssessmentService(classifier, segmenter)
    assert service.classifier_loaded
    assert service.segmenter_loaded
