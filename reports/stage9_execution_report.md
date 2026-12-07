# Stage 9 Execution Report

## Repository and environment

- Python 3.11.9
- PyTorch 2.15.0+cpu
- CUDA unavailable
- Existing Git working changes were preserved
- Existing baseline checkpoints were not overwritten

## Dataset reconciliation

- Lower Limb: 2,686 wound images, 2,686 masks, 2,757 healthy images, 2,686 exact suffix pairs.
- 322 image/mask dimension mismatches remain resolved by resizing rather than source mask replacement.
- Lower Limb masks are threshold-derived at 127 for the usable training manifest; source-binary status is not fully established.
- 139 Lower Limb exact duplicate groups contain 178 extra copies.
- CO2Wounds: 164 images, 164 masks, 52 binary-compatible masks, 112 excluded multiclass/non-binary masks.
- CO2Wounds test split: 3 records; this is not robust evidence.
- SurgWound: 686 verified Healing Status records match embedded question image names, with 480 train/103 validation/103 test.
- SurgWound has no patient/wound/observation identifiers or segmentation masks.

## Actual checkpoint baseline

- Classification best checkpoint: epoch 1; 852 test records; accuracy 98.7089%; macro F1 98.6905%; ROC-AUC 0.9972916375820188.
- Segmentation baseline: epoch 1; 366 test records; per-record Dice 0.409050139838942; per-pixel Dice 0.45699196481929893.

## Stage 9 segmentation experiment

- A bounded CPU-only 128px U-Net continuation used the existing checkpoint and wrote isolated candidates.
- First continuation: 2 epochs, independent test Dice 0.4880881233445173.
- Lower-learning-rate continuation: 3 epochs, independent test Dice 0.49036448864099036.
- Lower Limb candidate Dice: 0.49089709337729764.
- CO2Wounds candidate Dice: 0.42591931554779655 across 3 test records.
- Dice improvement: 0.08131434880204836 from the combined baseline.
- The 0.90-0.95 target was not reached.

## Unified inference

A unified `WoundAssessmentService` loaded the actual classification and segmentation checkpoints and processed representative JPEG data from Lower Limb, CO2Wounds, and decoded SurgWound embedded images. The test passed.

## Supervised task allocation

- Classification: Lower Limb wound-versus-healthy; SurgWound Healing Status remains separate; CO2Wounds has no genuine classification manifest.
- Segmentation: Lower Limb threshold-derived usable pairs and 52 verified binary CO2 masks.
- SurgWound: no supervised segmentation and no longitudinal training due to absent masks and identifiers.

## Validation

- Full tests must be rerun after report and test additions.
- The Stage 9 segmentation candidate is isolated under `models/segmentation/stage9/` and is not promoted as the original baseline.

## Readiness

No model is clinically ready. The classification result remains strong for its Lower Limb wound-versus-healthy test. The segmentation candidate improves the baseline but remains below the requested target and lacks robust CO2 and clinical validation.
