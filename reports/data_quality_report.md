# Data Quality Report

## Lower Limb V3

- Wound images: 2,686 JPG files.
- Wound masks: 2,686 JPG files.
- Normal images: 2,757 JPG files under `Nomal/`.
- Wound and normal dimensions: 331 x 331.
- Wound mask dimensions: 2,364 at 331 x 331 and 322 at 224 x 224.
- Numeric-suffix pairing: 2,686 paired records; no missing or orphaned pairs.
- Corrupted/unreadable files: 0 in the inspected image folders.
- Wound-main SHA-256 duplicates: 139 duplicate groups containing 178 extra copies.
- Wound-mask duplicates: 0.
- Normal duplicates: 0.
- Mask encoding: not confirmed binary; masks contain many grayscale values and require encoding validation before segmentation training.

## SurgWound

- Six JSON files are present.
- Question records: 3,435 train, 500 val, 979 test.
- Report records: 480 train, 69 val, 137 test.
- Total records: 5,600.
- Images are embedded in JSON base64 fields.
- No external image association files or patient/wound/observation identifiers were found.
- The record fields contain expert wound attributes and report text.
- Infection-risk and urgency fields must not be interpreted as clinically validated predictions.

## CO2Wounds

- 164 images, 164 masks, and 164 label TXT files.
- Exact stem pairing: 164 image/mask pairs.
- Corrupted/unreadable files: 0.
- Image and mask dimensions: 640 x 640.
- SHA-256 duplicates: none in the three folders.
- 52 masks contain only 0/255 values and are binary candidates.
- Other masks contain multiple grayscale values and are multiclass/non-binary candidates.
- TXT labels are YOLO-style bounding-box records with class IDs and normalized coordinates.

## Split status

- Classification manifest: 5,265 exact-deduplicated Lower Limb records.
- Binary segmentation manifest: 52 CO2 records with only 0/255 or single-value masks.
- Fixed seed: 42.
- Split proportions: 70 percent train, 15 percent validation, 15 percent test.
- Patient-level grouping is unavailable in the datasets, so these manifests use image-level or SHA-256 duplicate grouping only.
