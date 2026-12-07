import torch

from src.segmentation.metrics import segmentation_metrics


def test_segmentation_metrics_empty_and_perfect_masks():
    perfect_logits = torch.cat([torch.ones(1, 1, 4, 4), torch.full((1, 1, 4, 4), -10.0)], dim=0)
    perfect_targets = torch.cat([torch.ones(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)], dim=0)

    metrics = segmentation_metrics(perfect_logits, perfect_targets)

    assert metrics["dice"] > 0.99
    assert metrics["iou"] > 0.99
    assert metrics["specificity"] > 0.99
