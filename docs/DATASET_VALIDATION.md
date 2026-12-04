# Dataset Validation

## Checks

- Supported image format discovery.
- Pillow corruption and channel verification.
- SHA-256 duplicate detection.
- Annotation file discovery and JSON parsing.
- Missing image references.
- CO2-style exact image-mask stem pairing.
- Image-mask dimension comparison.
- Mask 2D shape and class-range validation.
- Split-name discovery for existing folders.
- Audit issue generation for every non-valid record.

## Not inferred

- Folder names do not establish wound categories.
- A plausible mask filename does not prove a valid mask.
- A question/answer JSON record does not establish a segmentation label.
- Missing patient identifiers cannot be invented.
- Missing observation dates cannot be invented.

## Leakage control

Patient identifiers should drive patient-level splits. If original train/validation/test directories exist, preserve them. The project must not combine existing test data into training.
