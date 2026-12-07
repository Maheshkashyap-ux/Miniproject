# Stage 8 Execution Report

## Completed

- Inspected architectures, training scripts, dataset adapters and saved checkpoints.
- Verified CPU-only Python/PyTorch environment.
- Reconfirmed 42-test baseline and existing independent split metrics.
- Audited segmentation mask readability and empty/full masks.
- Added explicit checkpoint overwrite protection and Stage 8 candidate paths.
- Added resume-from-checkpoint arguments to classification and segmentation trainers.
- Changed segmentation checkpoint selection to validation Dice.
- Corrected segmentation per-record metric aggregation.
- Prepared and tested a separate 686-record SurgWound Healing Status manifest.
- Generated Stage 8 classification, segmentation, cross-dataset, training and execution reports.

## Not completed

- No additional model training was launched because a longer run requires explicit time/resource authorization and source-confirmed Lower Limb masks remain a reliability concern.
- No held-out test set was used for model selection or hyperparameter tuning.
- SurgWound attribute model training was not started.
- GPU training remains unavailable.

## Actual results

- Classification: 98.7089% accuracy, 98.6905% macro F1, 0.9972916375820188 ROC-AUC.
- Segmentation: 0.409050139838942 Dice, 0.2854484541272398 IoU.
- Lower Limb segmentation: 0.4079 Dice over 363 test records.
- CO2Wounds segmentation: 0.5473 Dice over 3 test records, not robust evidence.

## Readiness

- Ready for UI integration only as an experimental clinical decision-support prototype, if the existing limitations are displayed.
- Not ready for clinical use or diagnosis.
- Not ready to claim improved segmentation or classification until a longer bounded validation-selected run is completed and evaluated.
