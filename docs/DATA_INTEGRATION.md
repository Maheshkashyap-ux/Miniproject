# Data Integration

## Active roots

- `data/raw/lower_limb_v3/`
- `data/raw/surgwound/`
- `data/raw/co2wounds/`

EBIS is not active.

## Lower Limb pairing

The adapter pairs `wound_main/wound_main-N.jpg` with `wound_mask/wound_mask-N.jpg` using the trailing numeric suffix. The original 331 x 331 and 224 x 224 masks are preserved locally; preprocessing resizes masks with nearest-neighbour interpolation and must not discard dimension mismatches silently.

## Classification grouping

The wound-versus-healthy manifest uses SHA-256 hashes for exact duplicate grouping. Exact duplicate copies are excluded from the manifest while preserving raw files.

## Segmentation grouping

Only CO2 masks with confirmed 0/255 or 0-only/255-only values enter the binary segmentation manifest. Lower Limb masks remain excluded until mask encoding is documented and validated.

## Splits

Training/validation/test manifests use a fixed seed of 42 and 70/15/15 proportions. These are image-level or duplicate-group splits because no patient/wound identifiers are available for these datasets.
