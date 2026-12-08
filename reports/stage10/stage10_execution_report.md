# Stage 10 Execution Report

## Repository status

- Git working tree was clean before changes.
- The existing Stage 10 notebook was present and is now completed with CPU fallback, guarded training, validation checkpoint selection, independent test evaluation, and Colab checkpoint download.
- Existing baseline checkpoints were preserved; Stage 10 candidate work remains isolated under `models/segmentation/stage10_candidates/`.

## Hardware and training status

- Platform: `Windows-10-10.0.26200-SP0`
- Python: `3.11.9`
- CUDA available: `False`
- GPU training: **not completed**. The notebook is ready, but it was not executed in Google Colab and no independent GPU run is claimed.
- CPU baseline and Stage 9 candidate metrics were independently reproduced locally.

## Verified segmentation results

- Baseline checkpoint: per-record Dice `0.409050`, IoU `0.285448`.
- Stage 9 candidate: per-record Dice `0.490364`, IoU `0.353658`.
- Improvement over baseline: `0.081314` Dice.
- The `0.90` desired and `0.95` stretch targets were not reached.
- Independent test split: `366` records.
- Lower Limb test Dice: `0.490897` across 363 records.
- CO2Wounds test Dice: `0.425919` across 3 records.

## Classification result

- Lower Limb wound-versus-healthy test accuracy: `0.987089`.
- Macro F1: `0.986905`.
- ROC-AUC: `0.997292`.
- CO2Wounds classification is not claimed because genuine category labels are not established.
- SurgWound is restricted to verified attribute prediction, especially Healing Status.

## Dataset and leakage findings

- Segmentation split: 1839 train, 355 validation, 366 test.
- Classification split: 3448 train, 965 validation, 852 test.
- The preparation method uses SHA-256 exact deduplication and 8x8 dHash perceptual grouping.
- Patient/wound-level independence cannot be established because identifiers are absent.

## Remaining limitations

- No mask truth-quality audit establishes Lower Limb masks as manually confirmed binary masks.
- CO2Wounds contributes 52 binary-compatible masks only; it has a 3-record test subset.
- SurgWound contains no genuine masks or longitudinal identifiers.
- No clinical validation or external-domain test set is available.

## Exact next step

Run the existing notebook in a GPU Colab runtime with `RUN_TRAINING=True`, validate the 256 px pretrained experiment on the existing validation split, evaluate the selected candidate once on the unchanged test split, and download the isolated checkpoint.
