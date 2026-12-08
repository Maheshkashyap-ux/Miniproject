# WoundTrack Edge

WoundTrack Edge is a modular research prototype for wound image assessment, segmentation, dataset validation, classification, longitudinal observation records, API inference, and a Streamlit interface.

> This repository is not clinically validated. No result below is a diagnosis or treatment recommendation.

## Current status

The project is **research-ready for local evaluation and Google Colab continuation**, but full GPU training and clinical validation remain incomplete.

- Existing test suite: 47 tests passing.
- Git repository: https://github.com/Maheshkashyap-ux/Miniproject
- Colab notebook: [notebooks/stage10_colab_segmentation_training.ipynb](notebooks/stage10_colab_segmentation_training.ipynb)
- Stage 10 report: [reports/stage10/stage10_execution_report.md](reports/stage10/stage10_execution_report.md)
- Stage 10 model readiness: [reports/stage10/stage10_model_readiness.json](reports/stage10/stage10_model_readiness.json)

## Verified datasets

| Dataset | Verified use | Actual contribution |
|---|---|---|
| Lower Limb V3 | Wound segmentation and wound-versus-healthy classification | 2,686 wound images, 2,686 masks, 2,757 healthy images, 2,508 deduplicated usable segmentation pairs |
| CO2Wounds | Binary wound segmentation only | 164 images/masks; 52 binary-compatible masks; 112 incompatible masks excluded |
| SurgWound | Healing Status and verified JSON attributes | 686 verified Healing Status records; no genuine masks or patient/wound identifiers |

Dataset identity is preserved. CO2Wounds is not assigned invented category labels, and SurgWound is not converted into segmentation or longitudinal data.

## Segmentation results

Architecture: 128 x 128 binary U-Net with 8 base channels.

| Model | Test records | Per-record Dice | Per-record IoU | Pixel Dice |
|---|---:|---:|---:|---:|
| Existing baseline | 366 | 40.9050% | 28.5448% | 45.6992% |
| Stage 9 CPU continuation | 366 | 49.0364% | 35.3658% | 53.5323% |

- Lower Limb candidate: 363 test records, 49.0897% Dice.
- CO2Wounds candidate: 3 test records, 42.5919% Dice.
- Desired target: 90% Dice.
- Stretch target: 95% Dice.
- Neither target was reached.

The Stage 9 candidate is isolated at `models/segmentation/stage9/best_model.pth`. Existing baseline checkpoints were preserved.

## Classification results

Architecture: ResNet-18 for Lower Limb wound-versus-healthy classification.

- Test records: 852.
- Accuracy: 98.7089%.
- Macro F1: 98.6905%.
- ROC-AUC: 99.7292%.
- Healthy precision/recall/F1: 98.5356% / 99.1579% / 98.8458%.
- Wound precision/recall/F1: 98.9305% / 98.1432% / 98.5353%.
- Confusion matrix: `[[471, 4], [7, 370]]`.

These values apply only to Lower Limb wound-versus-healthy testing. They do not establish cross-dataset or clinical reliability.

## Stage 10 Colab status

The existing notebook is ready to run, but GPU training has not completed and no Stage 10 checkpoint exists:

- Mount Google Drive.
- Detect CUDA and fall back to CPU.
- Use fixed-seed 70/15/15 grouped train/validation/test data.
- Train U-Net or pretrained ResNet34 U-Net candidates separately.
- Select best checkpoints by validation Dice, never test Dice.
- Save candidates under `models/segmentation/stage10_candidates/`.
- Evaluate independently once on the unchanged test split.

## Setup on Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

## Dataset placement

Raw datasets are expected under:

- `data/raw/lower_limb_v3/`
- `data/raw/surgwound/`
- `data/raw/co2wounds/`

## Known limitations

- Lower Limb mask encoding was thresholded to binary at 127 and is not source-confirmed binary ground truth.
- The combined test split has only 3 CO2Wounds test records.
- Patient/wound/observation identifiers are unavailable, so patient-level leakage cannot be proven.
- SurgWound has no repeated observations for longitudinal healing tracking.
- No external clinical dataset or clinical validation exists.

## Clinical disclaimer

WoundTrack Edge produces computational observations and monitoring indicators. It does not diagnose disease or complications. Clinical decisions must be made by qualified healthcare professionals.
