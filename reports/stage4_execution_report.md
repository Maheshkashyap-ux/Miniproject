# Stage 4 Execution Report

## Audit status

The repository was synchronized to the existing `main` branch before changes. The existing suite passed 35 tests in the Stage 3 baseline. Hardware verification found CPU-only PyTorch 2.15.0 and no CUDA device.

## Dataset status

- Lower Limb V3: 2,686 wound images, 2,686 wound masks, and 2,757 healthy images under `Nomal/`.
- CO2Wounds: 164 JPEG/PNG images, 164 masks, and 164 TXT label files.
- SurgWound: 5,600 question/report JSON records with embedded base64 image fields.
- EBIS: removed from the active scope.

Lower Limb exact-deduplicated classification manifests contain 5,265 records. The segmentation manifest contains 2,560 records: 2,508 Lower Limb thresholded pairs and 52 binary-compatible CO2 pairs.

## Model status

- ResNet-18 classification checkpoint loaded successfully on CPU.
- Legacy 790-record independent test accuracy: 98.1013%; superseded for audit purposes by the perceptual-grouped 852-record result.
- Corrected test accuracy: 98.70892018779343%; ROC-AUC: 0.9972916375820188.
- U-Net segmentation checkpoint available and evaluated; overall Dice 0.409050139838942 and IoU 0.2854484541272398.
- No model claims infection, healing stage, or clinical diagnosis.

## Application status

- FastAPI `/api` routes implemented for health, patients, wounds, analysis, observations, history, metrics, and dashboard summary.
- SQLite patient, wound, observation, and prediction database models implemented.
- Streamlit dashboard implements dashboard, patient, assessment, follow-up, analytics, reports, and settings screens.
- Webcam capture and upload capture are available.
- Downloadable text and PDF report support is implemented.

## Verification status

- Stage 5 suite: 41 tests passed.
- Live API health and metrics endpoints were verified.
- Live database dashboard summary returned actual zero counts before demonstration records were created.
- Streamlit startup requires a final dedicated health probe.

## Git status

- Stage 4 implementation commit: `ea01151`.
- Branch `main` pushed and synchronized with `origin/main`.

## Remaining limitations

- Segmentation was trained for one CPU epoch at 128x128 resolution; it requires stronger hardware and more epochs for practical performance.
- No independent clinical validation was performed.
- Physical area in cm² is not calculated without calibration.
- SurgWound is retained as an attribute/report dataset only because its verified longitudinal and segmentation usability is not established.
