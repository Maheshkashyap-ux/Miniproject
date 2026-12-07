# WoundTrack Edge

WoundTrack Edge is a modular, research-oriented wound monitoring system for dataset inspection, segmentation, feature extraction, longitudinal observation tracking, alerts, API services, and a Streamlit dashboard.

## Current implementation status

The first runnable slice contains the project scaffold, configuration, and dataset inspection/validation tools. It does not download datasets or train or claim an AI model.

## Setup on Windows

Use Python 3.11. The workspace currently selected interpreter may differ; verify it before installing dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset placement

Place manually downloaded data only under:

- `data/raw/lower_limb_v3/`
- `data/raw/surgwound/`
- `data/raw/co2wounds/`

Do not infer wound categories from folder names.

## Inspect datasets

```powershell
python scripts/inspect_datasets.py
```

This creates `data/metadata/dataset_inspection.json` and `data/metadata/dataset_summary.csv` plus a console report.

## Stage 3 training commands

```powershell
python scripts/smoke_training.py
python scripts/prepare_splits.py
python scripts/train_classifier.py --epochs 3 --batch-size 16 --learning-rate 0.0001 --seed 42
python scripts/train_segmentation.py --epochs 2 --batch-size 4 --learning-rate 0.001 --seed 42 --image-size 256
python scripts/evaluate_classification.py
python scripts/evaluate_segmentation.py
```

Training may run on CPU. It must not claim clinical validation or test-set tuning.

## Run tests

```powershell
pytest -q
```

## Clinical disclaimer

WoundTrack Edge produces computational observations and monitoring indicators. It does not diagnose disease or complications. Clinical decisions must be made by qualified healthcare professionals.
