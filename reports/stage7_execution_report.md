# Stage 7 Execution Report

## Result summary

Stage 7 checkpoint evaluation was completed using the existing independent test splits and CPU-only runtime. The existing saved models were loaded without retraining or checkpoint replacement.

## Verified implementation

- Existing classification and segmentation best checkpoints loaded successfully.
- Classification test: 852 records, 98.70892018779343% accuracy, 98.69051827364144% macro F1, 0.9972916375820188 ROC-AUC.
- Segmentation test: 366 records, 0.409050139838942 Dice, 0.2854484541272398 IoU.
- Lower Limb and CO2Wounds per-source segmentation metrics were generated.
- SurgWound was audited as a separate attribute task and excluded from segmentation and wound-versus-healthy training.
- FastAPI and inference code load actual saved checkpoints.
- Wound history operations are wound-ID scoped and calculate area reduction from the earliest observation.

## Test and validation status

- Existing suite: 41 passed before Stage 7 metric/report changes.
- Focused longitudinal suite: 4 passed after zero-area handling.
- Full suite must be rerun after all Stage 7 source/report changes.

## Remaining limitations

- No GPU hardware.
- One epoch for both checkpoints.
- Lower Limb masks require source-confirmed binary verification.
- CO2Wounds test sample count is 3.
- Patient and wound identifiers are unavailable for the dataset splits.
- SurgWound needs a separate attribute training pipeline.
- No clinical validation or calibration is available.

## Release status

NOT READY FOR CLINICAL USE. The models are computational prototypes with actual but limited independent test evidence.
