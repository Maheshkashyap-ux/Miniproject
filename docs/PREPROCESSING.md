# Preprocessing

## Images

- Load RGB-compatible images.
- Resize with bilinear interpolation.
- Normalize to floating-point values consistently.

## Masks

- Load grayscale masks.
- Resize with nearest-neighbour interpolation.
- Preserve mask values.
- Report and exclude unsupported mask encodings rather than silently binarizing them.

## Augmentation

Training-only horizontal flips, vertical flips, small rotations, and moderate brightness/contrast changes may be used with paired image/mask transforms. The initial implementation provides seeded paired flips.

## Determinism

Fixed split seed: 42.
