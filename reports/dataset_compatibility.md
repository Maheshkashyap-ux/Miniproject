# Dataset Compatibility Report

## Lower Limb V3

Supported tasks:

- Wound-versus-healthy classification using `wound_main/` and `Nomal/`.
- Binary segmentation using numeric-suffix pairs between `wound_main/` and `wound_mask/`.

Observed limitations:

- 2,686 numeric-suffix pairs are available.
- Masks are predominantly JPEG grayscale and not source-confirmed binary.
- Stage 5 uses a documented 127 threshold only for training preparation.
- 322 masks are 224 x 224 against 331 x 331 wound images.
- 139 wound-main SHA-256 duplicate groups contain 178 extra copies.

## CO2Wounds

Supported tasks:

- Binary segmentation for 52 masks with valid 0/255 or single-valued binary-compatible encoding.
- 164 exact stem-paired images/masks exist.
- YOLO-style TXT labels contain class IDs and normalized boxes.

Observed limitations:

- 164 masks exist, but many are multiclass or non-binary and are excluded from binary segmentation.
- TXT label class meanings require source-document verification before classification/object-detection use.

## SurgWound

Observed support:

- 5,600 embedded question/report records.
- Verified fields include wound location, healing status, closure method, exudate type, erythema, edema, infection risk assessment, urgency level, and report text.
- Embedded images are valid decodable base64 in all inspected records.

Observed limitations:

- No patient, wound, observation, or date identifiers were found in record keys.
- No segmentation masks exist.
- Healing status and expert risk fields are not longitudinal outcomes and must not be converted into infection or clinical-healing claims without appropriate supervision and validation.
