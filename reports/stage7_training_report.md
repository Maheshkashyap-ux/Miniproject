# Stage 7 Training and Evaluation Report

## Hardware and runtime

- Python: 3.11.9
- PyTorch: 2.15.0+cpu
- CUDA: unavailable
- GPU device count: 0
- No GPU training was attempted or claimed.

## Existing checkpoints verified

- Classification: `models/classification/best_model.pth`, epoch 1, validation loss 0.035793721051061454.
- Segmentation: `models/segmentation/best_model.pth`, epoch 1, validation loss 0.557610534131527.

Both checkpoints were loaded with CPU inference and re-evaluated once on their existing untouched test manifests.

## Classification

- Model: ResNet-18, wound-versus-healthy task.
- Test records: 852.
- Accuracy: 98.70892018779343%.
- Macro F1: 98.69051827364144%.
- Healthy precision/recall/F1: 98.53556485355649% / 99.1578947368421% / 98.84575026232949%.
- Wound precision/recall/F1: 98.93048128342246% / 98.14323607427056% / 98.53528628495339%.
- ROC-AUC: 0.9972916375820188.
- Confusion matrix: `[[471, 4], [7, 370]]`.
- Lower Limb only: the existing independent test is not a mixed-dataset classification set.
- CO2Wounds: no genuine classification manifest.
- SurgWound: no wound-versus-healthy labels; attribute training is a separate task.

This is a strong one-epoch Lower Limb wound-versus-healthy test result, but it is not clinical validation and patient/wound independence cannot be confirmed.

## Segmentation

- Model: U-Net, base channels 8.
- Test records: 366.
- Overall Dice: 0.409050139838942.
- Overall IoU: 0.2854484541272398.
- Overall precision: 0.3984766513066759.
- Overall recall/sensitivity: 0.7128290926205407.
- Lower Limb test records: 363; Dice 0.40790793426076744; IoU 0.2846053565926432.
- CO2Wounds test records: 3; Dice 0.5472570147980701; IoU 0.3874632558134303.
- SurgWound: not evaluated because it has no genuine segmentation masks.

The CO2Wounds result is not robust evidence because only 3 test records are present.

## Segmentation improvement findings

- Lower Limb masks are thresholded to binary at grayscale 127 rather than source-confirmed masks.
- Mask and image resizing correctly use nearest-neighbor and bilinear interpolation respectively.
- The loss is combined Dice+BCE.
- The checkpoint is only one epoch old.
- CO2Wounds test support is too small for a reliable per-dataset claim.
- Additional CPU training should be bounded, reproducible, and validated only on the untouched validation/test design.
- A threshold sweep and per-pixel aggregate metrics should be added before any training claim.

## SurgWound

SurgWound is not represented in classification or segmentation training. Its separate attribute audit has 686 Healing Status records (`Healed`: 406, `Not Healed`: 280) and 4914 valid question-file decoded images. It has no identified patient/wound/observation identifiers and no segmentation masks.

Valid integration plan: create controlled image-label associations, fixed seeded stratified attribute splits, and train an attribute model separately. Do not invent wound categories or longitudinal observations.

## Backend and longitudinal status

- The FastAPI assessment service loads both actual saved checkpoints by default.
- Observation history is filtered by the wound database identifier and compares only observations belonging to that wound.
- Area reduction is implemented as `(baseline - current) / baseline * 100` and wound observations require positive area values.
- Zero previous-area handling is guarded in the reusable longitudinal calculation.
- Physical area in cm2 remains unavailable without calibration.

## Status

- IMPLEMENTED: dataset audit, independent evaluation, checkpoint loading, wound-ID observation filtering.
- TRAINED: existing one-epoch classification and segmentation checkpoints.
- VALIDATED: test metrics, checkpoint loading, longitudinal calculations and existing test suite only within available evidence.
- PENDING: GPU training, additional bounded CPU training, clinical validation, source-confirmed masks, reliable CO2Wounds evaluation, and SurgWound attribute training.
