# Dataset Inspection Report

## Status

The first inspection run completed on 2026-12-04.

All four configured raw dataset folders exist, but they contain no recognized images or annotation files. The inspection therefore makes no claims about dataset size, wound categories, segmentation labels, or class distributions.

## Interpretation

- Confirmed segmentation labels: 0 for every configured dataset.
- Unlabelled/unconfirmed images: 0 for every configured dataset, because no recognized images are present.
- Training must not start until datasets are placed and annotation formats are documented and validated.

## Next step

Place datasets manually, rerun `python scripts/inspect_datasets.py`, inspect generated JSON/CSV outputs, and implement dataset-specific annotation adapters only after confirming each format.
