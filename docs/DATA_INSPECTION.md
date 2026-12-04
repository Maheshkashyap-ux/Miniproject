# Data Inspection

Actual inspection findings:

- Lower Limb wound: 2,686 JPG images and 2,686 JPG masks.
- Lower Limb normal: 2,757 JPG images under `Nomal/`.
- Lower Limb wound images: 331 x 331; normal images: 331 x 331.
- Lower Limb masks: 2,364 at 331 x 331 and 322 at 224 x 224.
- Numeric suffix pairing: 2,686 pairs, with no missing or orphaned pairs.
- Wound-main SHA-256 duplicates: 139 duplicate groups and 178 extra copies.
- SurgWound: 3,435 train questions, 500 val questions, 979 test questions, 480 train reports, 69 val reports, and 137 test reports.
- SurgWound JSON total: 5,600 records with embedded base64 image values.
- CO2Wounds: 164 JPEG/PNG images, 164 masks, and 164 TXT labels.
- CO2 exact stem pairing: 164 pairs.
- CO2 image and mask dimensions: 640 x 640.
- CO2 masks include binary and multiclass/non-binary variants.
- CO2 TXT labels contain YOLO-style class and normalized bounding-box values.

Published reference totals are not used to overwrite actual inspection results.
