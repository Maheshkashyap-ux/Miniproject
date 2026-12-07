# Stage 8 Cross-Dataset Report

## Lower Limb V3

- Classification test: 852 records, 98.7089% accuracy.
- Segmentation test: 363 records, 0.4079 Dice, 0.2846 IoU.
- Masks are paired to wounds by numeric suffix.
- 322 image/mask dimension mismatches were already documented and handled by resizing.
- Mask values are threshold-derived at 127 rather than source-confirmed binary masks.

## CO2Wounds

- Segmentation test: 3 records.
- Reported Dice: 0.5473; IoU: 0.3875.
- These values are not robust cross-dataset evidence.
- Training and validation contain 47 and 2 source-confirmed binary masks respectively.
- No genuine CO2Wounds classification labels were invented.

## SurgWound

- 686 Healing Status records match 686 question JSON image names; no duplicate image names were found.
- Separate fixed-seed manifest: 480 train, 103 validation, 103 test.
- No patient, wound, observation or date identifiers were found.
- No segmentation masks were found.
- It is not included in classification or segmentation training.
- Healing Status is the only demonstrated separate attribute task at this stage.

## Domain and leakage limitations

- Patient-level and wound-level independent validation is not possible with the available identifiers.
- Existing split methods use exact SHA-256 deduplication and 8x8 dHash grouping.
- No exact or near-duplicate cross-split overlap was reported by the existing validation audit.
- Test sets are isolated from model selection in the existing evaluation scripts.
