# Model Architecture

## Segmentation

A reusable U-Net accepts RGB tensors and produces a single-channel binary wound mask. The primary training loss should combine Dice and BCE. Training is not started until binary mask encoding and loader smoke tests are verified.

## Wound-versus-healthy classification

A ResNet-18 backbone is configured for two classes: Wound and Healthy. This classification is limited to Lower Limb V3 semantics and does not imply healing stage or other wound categories.

## SurgWound attributes

The dataset exposes supervised field values and report text, but no patient/timeline identifiers. Implement attribute/report tasks independently after field and embedded-image association validation.

## CO2 segmentation

CO2Wounds is kept separate from Lower Limb segmentation. Only confirmed binary masks enter this dataset-specific segmentation evaluation.

## Longitudinal monitoring

No component should fabricate temporal sequences. Follow-up wound observations require real patient/wound IDs and dates from the application database.
