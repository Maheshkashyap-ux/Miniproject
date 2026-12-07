"""Binary segmentation metrics."""

import torch


def segmentation_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict:
    probabilities = torch.sigmoid(logits)
    predicted = (probabilities >= threshold).to(torch.uint8)
    targets = (targets >= 0.5).to(torch.uint8)

    predicted_flat = predicted.reshape(-1)
    target_flat = targets.reshape(-1)

    true_positive = ((predicted_flat == 1) & (target_flat == 1)).sum().item()
    true_negative = ((predicted_flat == 0) & (target_flat == 0)).sum().item()
    false_positive = ((predicted_flat == 1) & (target_flat == 0)).sum().item()
    false_negative = ((predicted_flat == 0) & (target_flat == 1)).sum().item()

    smooth = 1e-7
    dice = (2 * true_positive + smooth) / (2 * true_positive + false_positive + false_negative + smooth)
    iou = (true_positive + smooth) / (true_positive + false_positive + false_negative + smooth)
    precision = (true_positive + smooth) / (true_positive + false_positive + smooth)
    recall = (true_positive + smooth) / (true_positive + false_negative + smooth)
    specificity = (true_negative + smooth) / (true_negative + false_positive + smooth)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
    }
