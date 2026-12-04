# WoundTrack Edge Project Architecture

## Purpose

WoundTrack Edge integrates wound image dataset discovery, validation, preprocessing, future segmentation/classification, longitudinal monitoring, API services, and a Streamlit dashboard.

## Source layout

- `src/datasets/`: common record types and dataset-specific adapters.
- `src/data/`: existing discovery, parsing, statistics, and validation utilities.
- `src/preprocessing/`: RGB loading, resizing, normalization, masks, augmentation.
- `src/validation/`: checksums, corrupted-image checks, and quality audit utilities.
- `src/segmentation/`, `src/classification/`, `src/features/`, `src/longitudinal/`, `src/alerts/`, `src/patients/`, `src/database/`, `src/api/`, `src/evaluation/`, `src/utils/`: extensible application modules.
- `frontend/`: Streamlit pages.
- `scripts/`: inspection and report generation commands.
- `tests/`: unit and integration tests.
- `reports/datasets/`: machine-readable inspection reports.

## Data flow

1. Dataset adapter discovers files and records.
2. Validation checks corruption, annotation presence, mask pairing, dimensions, duplicates, and splits.
3. Preprocessing creates RGB tensors and nearest-neighbour resized masks.
4. Future training uses only training augmentations and patient-level splits where metadata permits.
5. Future inference produces image-derived measurements, with no automatic clinical diagnosis.

## Security boundaries

Raw datasets, processed images, patient records, and model weights are excluded from Git. Credentials must not be stored in source files.
