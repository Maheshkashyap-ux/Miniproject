# Training Results

## Classification

- Architecture: pretrained option available, ResNet-18 used with pretrained weights disabled for the first run.
- Dataset: Lower Limb V3, wound versus healthy.
- Training records: 5,265 exact-deduplicated records.
- Untouched test records: 790.
- Epochs: 1 completed CPU epoch before the bounded run was stopped.
- Test accuracy: 98.1013%.
- Healthy precision/recall/F1: 97.2772% / 98.9924% / 98.1273%.
- Wound precision/recall/F1: 98.9637% / 97.2010% / 98.0745%.
- ROC-AUC: 0.9966799341.
- Confusion matrix: 393 Healthy true, 382 Wound true, 4 Healthy false positives, 11 Wound false negatives.

These are test-set results from the first actual trained checkpoint. They are not clinical validation.

## Segmentation

Status: Training was attempted for one epoch on CPU but did not complete within the practical run window. No checkpoint or test metrics are claimed.
