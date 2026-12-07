# Final Dataset Status

## Lower Limb V3

- Wound-main images: 2,686.
- Wound-mask images: 2,686.
- Healthy/normal images: 2,757.
- Image-mask numeric-suffix pairs: 2,686.
- Exact-deduplicated wound-main duplicate groups: 139, with 178 extra copies.
- Mask dimensions: 331 x 331 for 2,364 masks and 224 x 224 for 322 masks.
- Lower Limb wound masks require a documented 127 threshold for binary conversion and are not source-confirmed as binary masks.

## CO2Wounds

- JPEG/PNG images: 164.
- Masks: 164.
- TXT labels: 164.
- Exact stem pairs: 164.
- Binary-compatible masks: 52.
- Multiclass or non-binary masks: present and excluded from binary segmentation manifests.
- Labels are YOLO-style normalized bounding boxes and class IDs; class meanings require source verification.

## SurgWound

- Six JSON files present.
- 5,600 question/report records.
- Images are embedded as base64 fields.
- No patient, wound, observation, or date identifiers found in the inspected key inventory.
- No segmentation masks found.
- No artificial healing or infection target is inferred.

## Active task compatibility

- Wound-versus-healthy classification: verified Lower Limb task.
- Binary segmentation: Lower Limb thresholded pairs plus 52 CO2 binary masks.
- SurgWound attributes/reports: possible future task only after association and label validation.
- Longitudinal training: blocked until genuine repeated observations with identifiers and dates are available.
