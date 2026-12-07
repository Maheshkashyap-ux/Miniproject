# Dataset Contribution Report

## Lower Limb V3

Contribution:

- Wound-versus-healthy classification using `wound_main/` and `Nomal/`.
- Binary segmentation using 2,508 exact-deduplicated, numeric-suffix-paired wounds after thresholding masks at 127.

Limitation:

- Source masks are not source-confirmed binary; thresholded segmentation is a preprocessing decision.
- 322 masks are 224 x 224 versus 331 x 331 images.

## CO2Wounds

Contribution:

- 164 exact image/mask pairs.
- 52 binary-compatible masks used for binary segmentation.

Limitation:

- 112 masks are multiclass or non-binary and excluded from binary segmentation.
- TXT labels require verified class meanings before object-detection/classification use.

## SurgWound

Contribution:

- 5,600 embedded question/report records.
- 5,600 decodable images.
- 686 verified `Healing Status` records: 406 Healed and 280 Not Healed.

A separate attribute classifier is justified, but has not been trained in this stage.


Contribution:

- 5,600 valid question/report records and 5,600 decodable embedded images.
- 686 `Healing Status` multi-choice records are a possible separate supervised attribute task.

Limitation:

- No segmentation masks.
- No patient, wound, observation, or date identifier keys.
- No longitudinal training.
- Infection-risk and urgency fields are expert labels, not clinical diagnoses.
