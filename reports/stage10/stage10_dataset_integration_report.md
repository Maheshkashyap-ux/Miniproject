# Stage 10 Dataset Integration Report

## Lower Limb V3

- Exact segmentation pairs: `2686`.
- Usable segmentation records: `2508`.
- Wound/healthy classification is supported.
- Masks are thresholded from grayscale for the usable manifest and should not be described as independently confirmed ground truth.

## CO2Wounds

- Binary-compatible segmentation masks: `52`.
- Multiclass/non-binary masks excluded: `112`.
- Segmentation-only contribution: `{'train': 47, 'validation': 2, 'test': 3}`.
- No genuine category-label manifest is used for classification.

## SurgWound

- Verified Healing Status records: `686`.
- Matching embedded image names: `686`.
- Label distribution: `{'Healed': 406, 'Not Healed': 280}`.
- It contributes attribute/classification support only.
- No segmentation masks or patient/wound/observation identifiers were invented or used.

## Unified inference

The pipeline keeps dataset identity and supported tasks separate. It accepts an arbitrary image and applies wound-presence classification and binary segmentation where checkpoints are available, while SurgWound remains a task-specific attribute model.
