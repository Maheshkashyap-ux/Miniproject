# Stage 8 Training Report

## Hardware and runtime

- Python: 3.11.9
- PyTorch: 2.15.0+cpu
- CUDA: unavailable
- Device: CPU
- GPU training not attempted.

## Existing training state

- Classification checkpoint: `models/classification/best_model.pth`
- Classification checkpoint metadata: epoch 1, validation loss 0.035793721051061454
- Segmentation checkpoint: `models/segmentation/best_model.pth`
- Segmentation checkpoint metadata: epoch 1, validation loss 0.557610534131527
- Additional Stage 8 model training: not completed in this pass.

## Training safeguards implemented

- Existing checkpoint paths are not replaced unless `--allow-overwrite` is explicitly supplied.
- Default training writes candidate checkpoints under `models/{classification,segmentation}/stage8/`.
- Resume-from-checkpoint support was added to both trainers.
- Segmentation checkpoint selection now uses validation Dice; validation Dice and IoU are per-record averages.
- Segmentation validation metric aggregation was corrected to divide by test/validation record count rather than batch count.
- Training scripts retain fixed seed, learning-rate scheduling and early stopping behavior.

## Data distributions

- Classification train: 1,709 Wound, 1,739 Healthy.
- Classification validation: 422 Wound, 543 Healthy.
- Classification test: 377 Wound, 475 Healthy.
- Segmentation train/validation/test: 1,839 / 355 / 366 records.
- SurgWound Healing Status: 480 train, 103 validation, 103 test.

## Evaluation

- Classification test accuracy: 98.7089%; macro F1: 98.6905%; ROC-AUC: 0.9973.
- Segmentation overall Dice: 0.4090; IoU: 0.2854.
- No 90% segmentation claim is made.
