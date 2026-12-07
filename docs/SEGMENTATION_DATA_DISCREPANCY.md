# Segmentation Data Discrepancy Report

## Reported result

A Stage 2 report stated that only 52 segmentation records were generated.

## Root cause

The Stage 2 `prepare_segmentation()` implementation looped only through `data/raw/co2wounds/JPEGImages/` and `data/raw/co2wounds/Mask/`. It never read `data/raw/lower_limb_v3/wound_main/` or `data/raw/lower_limb_v3/wound_mask/`.

Its binary-mask filter also intentionally accepted only CO2 masks whose grayscale values were exactly 0/255 or single-valued 0/255 candidates.

## Verified Lower Limb data

- 2,686 wound images and 2,686 numeric-suffix matching masks.
- 139 exact SHA-256 duplicate groups in wound-main images, representing 178 extra duplicate copies.
- 2,508 unique wound image records remain after exact duplicate removal.
- 322 masks are 224 x 224 while corresponding wound images are 331 x 331.
- Lower Limb masks are JPEG grayscale images with a visually clear bright wound region and dark background.
- The masks are not formally source-documented as binary. Stage 3 converts their grayscale content to binary using a 127 threshold and records this conversion in the manifest.

## Verified CO2 data

- 164 image/mask pairs.
- 52 masks have confirmed 0/255 or single-color 0/255-compatible values for the binary subset.
- All 164 remain identifiable as CO2 records, but multiclass/non-binary masks are excluded from binary segmentation training.

## Current eligible subset

- 2,508 Lower Limb unique pairs.
- 52 CO2 binary pairs.
- Total binary segmentation manifest: 2,560 records.

No pair was excluded due to numeric filename mismatch. Lower Limb mismatch exclusions are limited to exact duplicate copies and dimension/foreground validity checks. Mask thresholding is a documented preprocessing rule, not a claim that the source masks are officially binary.
