# Training Results

## Classification

- Architecture: pretrained option available, ResNet-18 used with pretrained weights disabled for the first run.
- Dataset: Lower Limb V3, wound versus healthy.
- Perceptual-grouped training records: 3,448.
- Perceptual-grouped untouched test records: 852.
- Epochs: 1 completed CPU epoch.
- Test accuracy: 98.70892018779343%.
- Healthy precision/recall/F1: 98.53556485355649% / 99.1578947368421% / 98.84575026232949%.
- Wound precision/recall/F1: 98.93048128342246% / 98.14323607427056% / 98.53528628495339%.
- ROC-AUC: 0.9972916375820188.
- Confusion matrix: 471 Healthy true, 370 Wound true, 4 Healthy false positives, 7 Wound false negatives.

These are test-set results from the first actual trained checkpoint. They are not clinical validation.

## Segmentation

Status: One 128x128 CPU epoch completed. The best checkpoint has validation loss 0.557610534131527. Independent test Dice/IoU is 0.409050139838942 / 0.2854484541272398 overall, with Lower Limb 0.40790793426076744 / 0.2846053565926432 and CO2Wounds 0.5472570147980701 / 0.3874632558134303.
