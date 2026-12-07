# Stage 9 Model Readiness

## Segmentation Dice improvement

Yes, for the measured isolated candidate: overall test Dice improved from 0.409050139838942 to 0.49036448864099036. Per-pixel Dice improved from 0.45699196481929893 to 0.5353230949759762.

## 0.90-0.95 target

No. The target was not reached.

## Classification reliability

The existing checkpoint remains reliable on the 852-record independent Lower Limb wound-versus-healthy test: 98.7089% accuracy, 98.6905% macro F1, 0.9972916375820188 ROC-AUC. This does not establish cross-dataset or clinical reliability.

## Unified inference compatibility

Verified: the existing service processes Lower Limb, CO2Wounds and decoded SurgWound embedded JPEG input without dataset-specific routing.

## Supervised dataset contribution

- Lower Limb: wound-versus-healthy classification and segmentation.
- CO2Wounds: segmentation only, with 52 verified binary masks.
- SurgWound: separate Healing Status attribute manifest only; no segmentation or longitudinal training.

## Independent test metrics

- Combined segmentation baseline: Dice 0.4090, IoU 0.2854.
- Combined Stage 9 candidate: Dice 0.4904, IoU 0.3537.
- Lower Limb candidate: Dice 0.4909, IoU 0.3543 over 363 records.
- CO2Wounds candidate: Dice 0.4259, IoU 0.2815 over 3 records.

## Remaining work

- Source-confirm Lower Limb mask encoding and boundary quality.
- Rebuild a robust CO2 test split with substantially more usable records.
- Continue bounded architecture and resolution experiments only after data quality is resolved.
- Add candidate classification/attribute training if justified.
- Add true calibration, uncertainty, and longitudinal validation.
- Complete clinical validation and privacy/security review before clinical use.
