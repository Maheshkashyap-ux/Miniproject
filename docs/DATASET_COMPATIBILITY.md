# Dataset Compatibility

## Lower Limb V3

Confirmed support:

- Wound-versus-healthy classification using `wound_main/` and `Nomal/`.
- Segmentation pairing using numeric suffixes between `wound_main/` and `wound_mask/`.

Limitations:

- 139 SHA-256 duplicate groups contain 178 extra wound-main copies.
- 322 wound masks are 224 x 224 while corresponding wound images are 331 x 331.
- Wound-mask value encoding is not confirmed binary; preprocessing must not silently assume a binary mask.
- No patient or repeated-observation identifiers were found in the local structure.

## SurgWound

Confirmed support:

- Visual question answering and report-generation records are available in the six JSON files.
- Valid attribute fields include location, healing status, closure method, exudate type, erythema, edema, infection-risk assessment, and urgency level.
- Images are embedded in JSON as base64 values.

Limitations:

- No external image files or patient/wound/observation identifiers were found.
- Infection-risk and urgency fields are expert annotations, not a model-established clinical diagnosis.
- The dataset does not provide segmentation masks.

## CO2Wounds

Confirmed support:

- 164 exact stem-paired JPEG and mask records.
- 52 masks contain only 0/255 and are candidates for binary segmentation after dimensions and annotations are validated.
- 164 YOLO-style TXT labels contain class IDs and normalized bounding-box coordinates.

Limitations:

- Many masks contain multiclass or non-binary grayscale values.
- YOLO label class definitions require source-document verification before classification training.

## Unsupported claims

- EBIS is inactive and must not contribute to the active scope.
- No dataset alone establishes repeated longitudinal healing observations.
- No model distinguishes arbitrary wound categories unless category labels are independently verified.
