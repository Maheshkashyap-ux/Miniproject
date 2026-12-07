# Model Validation Report

## Classification audit

The existing ResNet-18 checkpoint is a real trained checkpoint with epoch metadata equal to 1 and validation loss 0.035793721051061454.

Perceptual-grouped split counts:

- Training: 3,448 records.
- Validation: 965 records.
- Untouched test: 852 records.
- Healthy test support: 475.
- Wound test support: 377.

Perceptual leakage audit:

- Train/validation dHash Hamming <= 5 overlaps: 0.
- Train/test dHash Hamming <= 5 overlaps: 0.
- Validation/test dHash Hamming <= 5 overlaps: 0.

Independent test metrics:

- Accuracy: 98.70892018779343%.
- Healthy precision/recall/F1: 98.53556485355649% / 99.1578947368421% / 98.84575026232949%.
- Wound precision/recall/F1: 98.93048128342246% / 98.14323607427056% / 98.53528628495339%.
- ROC-AUC: 0.9972916375820188.
- Confusion matrix: [[471, 4], [7, 370]].
- Validation ECE (10 bins): 0.0143397964.
- Validation Brier score: 0.0129012643.

Patient/wound identifiers are unavailable, so the split uses SHA-256 exact-deduplication and 8x8 dHash perceptual grouping. This is not patient-level grouping.

## Segmentation audit

Perceptual-grouped segmentation split counts:

- Training: 1,839 records.
- Validation: 355 records.
- Untouched test: 366 records.
- Lower Limb test source: 363 records.
- CO2Wounds test source: 3 records.
- Perceptual cross-split dHash overlaps: 0.

Actual U-Net test metrics:

- Overall Dice: 0.409050139838942.
- Overall IoU: 0.2854484541272398.
- Overall precision: 0.3984766513066759.
- Overall recall/sensitivity: 0.7128290926205407.
- Overall specificity: 0.8863779717863541.
- Lower Limb Dice/IoU: 0.40790793426076744 / 0.2846053565926432.
- CO2Wounds Dice/IoU: 0.5472570147980701 / 0.3874632558134303.

Segmentation metrics are per-record averages. Clinical validation remains pending.
