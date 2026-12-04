# Preprocessing Pipeline

## Operations

- Load images with Pillow and convert to RGB.
- Resize images using bilinear interpolation.
- Resize segmentation masks using nearest-neighbour interpolation.
- Normalize RGB pixels to `[0, 1]`.
- Validate 2D masks and report binary or multiclass structure.
- Apply horizontal/vertical geometric augmentation only during training.
- Preserve image/mask correspondence for every augmented pair.

## Determinism

Validation and test preprocessing remain deterministic. Training augmentation accepts an optional seed for reproducible synthetic tests.

## Wound boundaries

Do not use transformations that blur or resize masks with linear interpolation. Crop or resize operations must be applied consistently to images and masks.
