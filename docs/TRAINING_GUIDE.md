# Training Guide

## Before training

1. Run `python scripts/inspect_datasets.py`.
2. Run `python scripts/generate_reports.py`.
3. Run `python scripts/prepare_splits.py`.
4. Run `python -m pytest -q`.
5. Do not start full training until binary mask encoding is documented and the selected data subset is accepted.

## Classification

The Lower Limb classification task uses wound-main as `Wound` and `Nomal/` as `Healthy`. The manifest excludes exact SHA-256 duplicates. It uses a fixed 42 seed and 70/15/15 split.

## Segmentation

The corrected binary segmentation manifest contains 2,508 exact-deduplicated Lower Limb pairs plus 52 CO2 masks whose unique grayscale values are compatible with binary 0/255 encoding. Lower Limb grayscale masks use a documented 127 threshold because the source has not provided a separate mask-encoding specification.

## Smoke testing

Before full training:

- Run U-Net forward shape tests.
- Run ResNet forward shape tests.
- Run a single batch.
- Verify loss calculation.
- Verify checkpoint save/load.
- Verify CPU fallback.

No full training run is required for this stage.
