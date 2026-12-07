# Model Evaluation

## Rules

- The test split is untouched and is not used for threshold tuning or hyperparameter selection.
- Classification accuracy, precision, recall, F1, confusion matrix, and ROC-AUC are reported only after test evaluation.
- Segmentation dice, IoU, precision, recall, sensitivity, and specificity are reported separately overall and by dataset source.
- Training and validation curves are diagnostic only.

## Lower Limb segmentation threshold

Lower Limb masks are grayscale JPEG masks. Stage 3 uses a documented 127 threshold to create binary masks. This is not an independent clinical or source-validated mask encoding claim.

## Clinical limitation

Wound-area reduction does not establish infection reduction or clinical healing. Results require interpretation by a qualified healthcare professional.
